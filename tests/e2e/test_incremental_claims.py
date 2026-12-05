import json
from collections import Counter

import httpx
import pandas as pd
import pytest
from test_batch_labeling import (
    QUOTE,
    URL,
    batch_config,
    make_candidate,
    make_rules,
    remote_model,
    submitted,
    tool_reply,
)

from codebench_pipeline.batch_labeling_config import JuryConfig
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, validated_frame
from codebench_pipeline.grounding_tables import GuardedLabeling, verify_live_support
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_checkpoint_io import _RunLabelingCheckpoints
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_claims import ClaimHistory, RowClaims
from codebench_pipeline.labeling_completion import BatchExecution
from codebench_pipeline.labeling_jury_protocol import GroundedProposal
from codebench_pipeline.labeling_stage_settings import ProposalRules
from codebench_pipeline.labeling_tables import failures_from_attempts, proposed_from_attempts
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.stage_configuration import (
    GuardedLabelingConfig,
    ScopedAnnotationConfig,
    ScopedBatchConfig,
)
from codebench_pipeline.storage import IntegrityError


def test_review_resume_audit_and_publication(tmp_path, monkeypatch):
    class WorkerCrash(RuntimeError):
        pass

    calls = Counter()
    ids = ("recovered", "conflict", "compatible", "stale", "cross_row", "stale_judge", "unendorsed")
    other_url = URL + "/supplement"
    contradiction = "In default mode inspect modifies metadata."
    other_mode = "In repair mode inspect modifies metadata."
    fields = ("syntax", "description", "membership", "class", "severity")
    foreign_ref = None
    crashed = False

    def publisher(req):
        url = json.loads(req.content)["urls"][0]
        quote = {URL: QUOTE, other_url: contradiction, other_url + "-repair": other_mode}[url]
        calls["fetch", url] += 1
        return httpx.Response(
            200, json={"results": [{"url": url, "content": quote, "structured": {"quotes": [quote]}}]}
        )

    def defender(_url, raw, *_args):
        nonlocal foreign_ref, crashed
        messages = json.loads(raw)["messages"]
        row = json.loads(messages[1]["content"])
        identity = row["candidate"]["candidate_id"]
        packet = json.loads(messages[-1]["content"])
        state = RowClaims.model_validate_json(json.dumps(packet["evidence_state"]))
        assert packet["revision"] == state.revision
        calls["defender", identity] += 1
        refs = state.offered

        def fetch(url):
            return tool_reply(
                "page_fetch", {"url": url, "facet": "effect", "public_terms": [], "candidate_ids": [identity]}
            )

        if not refs:
            return fetch(URL)
        if identity == "recovered":
            foreign_ref = refs[0]
            if state.findings and not crashed:
                crashed = True
                raise WorkerCrash("after durable first review")
        if not state.pins:
            revision = state.parent if identity == "stale" else packet["revision"]
            ref = foreign_ref if identity == "cross_row" else refs[0]
            drafts = [
                {
                    "key": field,
                    "field": field,
                    "statement": QUOTE,
                    "applies_when": "default",
                    "passages": [ref],
                    "premises": [],
                }
                for field in fields
            ]
            return tool_reply("edit_claims", {"revision": revision, "upsert": drafts, "withdraw": []})
        if state.findings:
            if identity in {"conflict", "compatible"} and len(refs) == 1:
                return fetch(other_url if identity == "conflict" else other_url + "-repair")
            draft = state.drafts[0].model_dump(mode="json")
            assert draft["field"] == "severity"
            draft.update(
                statement="Low impact under the configured policy: inspection only.", premises=["description"]
            )
            return tool_reply(
                "edit_claims", {"revision": packet["revision"], "upsert": [draft], "withdraw": []}
            )
        return tool_reply("finalize", {"outcome": submitted(row, [refs[0]])})

    def independent_judge(_url, raw, *_args):
        body = json.loads(raw)
        assert body["model"] == "synthetic-judge" and "tools" not in body
        packet = json.loads(body["messages"][1]["content"])
        state = RowClaims.model_validate_json(json.dumps(packet["evidence_state"]))
        assert packet["revision"] == state.revision
        row = state.candidate_id
        kind = body["response_format"]["json_schema"]["name"]
        calls[kind, row] += 1
        if kind == "claim_review":
            findings = []
            conflict = None
            if row == "conflict" and state.pins:
                opposite = state.offered[-1]
                assert packet["passages"][opposite]["quote"] == contradiction
                conflict = dict(
                    pinned_key="description",
                    opposing_passages=[opposite],
                    incompatible_fact=contradiction,
                    same_conditions_because="Both specify the default mode.",
                )
            else:
                for claim in state.drafts:
                    disposition = "pin"
                    if not state.pins and claim.field == "severity":
                        disposition = "missing" if row in {"compatible", "conflict"} else "narrow"
                    findings.append(
                        dict(key=claim.key, finding=disposition, explanation="Check scope and wording.")
                    )
            verdict = dict(
                revision="0" * 64 if row == "stale_judge" else state.revision,
                findings=findings,
                conflict=conflict,
            )
        else:
            proposal = GroundedProposal.model_validate_json(json.dumps(packet["proposal"]))
            assert proposal.sha256 == packet["draft_sha256"] and proposal.claim_revision == state.revision
            verdict = dict(
                draft_sha256="0" * 64 if row == "unendorsed" else proposal.sha256,
                verdict="agree",
                disagreements=[],
            )
        return HTTPResponse(
            json.dumps(
                {
                    "id": "judge",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps(verdict)},
                        }
                    ],
                }
            ).encode(),
            "judge",
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(publisher))
    )
    monkeypatch.setattr("codebench_pipeline.batch_labeling.guarded_complete", defender)
    monkeypatch.setattr("codebench_pipeline.labeling_provider.complete", independent_judge)
    model, rules = remote_model(), make_rules()
    jury = JuryConfig(
        model=model.model_copy(update={"model": "synthetic-judge", "structured_output": "json_schema"}),
        evidence_mode="incremental",
    )
    batch = batch_config(tmp_path).model_copy(update={"jury": jury, "row_concurrency": 1})
    settings = ScopedAnnotationConfig(
        model=model,
        batch=ScopedBatchConfig.model_validate(batch.model_dump(exclude={"capacity", "retry_revision"})),
    )
    runner = GuardedLabeling(
        GuardedLabelingConfig.project(settings, rules),
        batch,
        BatchExecution.bind(None, GroundingCredentials(keenable="synthetic-key"), batch),
    )
    cache = LabelingCheckpointCache(tmp_path / "parent", tmp_path / "operations")
    retry = _RunLabelingCheckpoints(tmp_path / "retry", cache.operation_root, (cache,))

    def run(rows, destination, checkpoints):
        commands = validated_frame(
            [
                {
                    **make_candidate(i).model_dump(mode="json"),
                    "source_weight": 1.0,
                    "filter_decision": "eligible",
                    "filter_reason": "synthetic",
                }
                for i in rows
            ],
            FilteredCommandsTable,
        )
        return runner.attempts_for_generation(commands, tmp_path / destination, checkpoints, "b" * 64)

    with pytest.raises(WorkerCrash):
        run(["recovered"], "first", cache)
    assert calls["claim_review", "recovered"] == calls["fetch", URL] == 1
    attempts = run(ids, "resumed", retry)
    parquet = tmp_path / "attempts.parquet"
    attempts.to_parquet(parquet)
    restored = LabelingAttemptsTable.validate(pd.read_parquet(parquet))
    verify_live_support(restored, batch.grounding)
    policy = ProposalRules.from_rules(
        rules, expected_jury_binding=runner.execution.nonsecret_binding(batch, model)
    )
    assert set(proposed_from_attempts(restored, policy).candidate_id) == {"compatible", "recovered"}
    failures = failures_from_attempts(restored)
    assert dict(zip(failures.candidate_id, failures.failure_code)) == {
        "conflict": "pinned_evidence_conflict",
        "stale": "invalid_claim_transition",
        "cross_row": "invalid_claim_transition",
        "stale_judge": "invalid_claim_transition",
        "unendorsed": "jury_invalid_verdict",
    }
    audit = failures.attrs["pinned_evidence_conflicts"]["conflict"]
    state = ClaimHistory.model_validate_json(audit["claims"]).replay()
    assert state.conflict.pinned_key == "description" and state.conflict.opposing_passages == (
        state.offered[-1],
    )
    pages = json.loads(audit["pages"])
    receipts = json.loads(audit["grounding"])["provider_receipts"]
    assert [pages[r["page_id"]]["content"] for r in receipts] == [QUOTE, contradiction]
    assert (
        calls["fetch", URL] == len(ids)
        and calls["fetch", other_url] == calls["fetch", other_url + "-repair"] == 1
    )
    assert calls["claim_review", "recovered"] == 2 and calls["jury_verdict", "conflict"] == 0
    assert calls["claim_review", "stale"] == calls["claim_review", "cross_row"] == 0
    before = calls.copy()
    replay = run(("recovered", "conflict"), "terminal", retry)
    assert (
        calls == before
        and replay.attrs["pinned_evidence_conflicts"] == failures.attrs["pinned_evidence_conflicts"]
    )
    receipt = json.loads(restored.attrs["labeling_jury"]["recovered"])
    assert len(receipt["claims"]["waves"]) == 2
    receipt["claims"]["waves"][0]["review"]["findings"][0]["explanation"] += " changed"
    restored.attrs["labeling_jury"]["recovered"] = json.dumps(receipt)
    with pytest.raises(IntegrityError):
        proposed_from_attempts(restored, policy)
