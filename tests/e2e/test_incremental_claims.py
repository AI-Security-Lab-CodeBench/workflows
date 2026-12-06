import json
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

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
from codebench_pipeline.category_rules import SharedLabelingPolicy
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, validated_frame
from codebench_pipeline.grounding_tables import GuardedLabeling, verify_live_support
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_checkpoint_io import _RunLabelingCheckpoints
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_claims import ClaimFinding, ClaimHistory, ClaimReview, RowClaims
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


def test_gateway_tool_failure_receipts(tmp_path, monkeypatch):
    schema = "Required tool call did not match the offered function schema"
    limit = "Required tool call exceeded its output token budget"
    private = "synthetic-private-upstream-detail"
    responses = {
        "schema": {"error": {"code": "422", "message": schema}},
        "limit": {"error": {"code": "422", "message": limit}},
        "unknown": {"error": {"code": "422", "message": private}},
        "extra": {"error": {"code": "422", "message": schema, "debug": private}},
    }
    calls = Counter()

    class Gateway(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions" and body["tool_choice"] == "required"
            row = json.loads(body["messages"][1]["content"])["candidate"]["candidate_id"]
            calls[row] += 1
            self.send_response(422)
            self.end_headers()
            self.wfile.write(json.dumps(responses[row]).encode())

    model, rules = remote_model(), make_rules()
    batch = batch_config(tmp_path).model_copy(update={
        "inference_mode": "plain", "capacity": None,
        "jury": JuryConfig(model=model.model_copy(update={"structured_output": "json_schema"}), evidence_mode="incremental"),
    })
    settings = ScopedAnnotationConfig(
        model=model, batch=ScopedBatchConfig.model_validate(batch.model_dump(exclude={"retry_revision"}))
    )
    runner = GuardedLabeling(
        GuardedLabelingConfig.project(settings, rules), batch,
        BatchExecution.bind(None, GroundingCredentials(keenable="synthetic-key"), batch),
    )
    commands = validated_frame([
        {**make_candidate(row).model_dump(mode="json"), "source_weight": 1.0,
         "filter_decision": "eligible", "filter_reason": "synthetic"}
        for row in responses
    ], FilteredCommandsTable)
    with HTTPServer(("127.0.0.1", 0), Gateway) as server:
        monkeypatch.setenv("CODEBENCH_INFERENCE_GATEWAY", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("CODEBENCH_LITELLM_API_KEY", "synthetic-gateway-key")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            attempts = runner.attempts(commands, tmp_path)
        finally:
            server.shutdown()
            thread.join()
    assert calls == dict.fromkeys(responses, 1)
    policy = ProposalRules.from_rules(rules, expected_jury_binding=runner.execution.nonsecret_binding(batch, model))
    assert proposed_from_attempts(attempts, policy).empty
    failures = failures_from_attempts(attempts)
    generic = "Model request failed: HTTPError (HTTP 422)."
    expected = {"schema": f"Model request failed (HTTP 422): {schema}.",
                "limit": f"Model request failed (HTTP 422): {limit}.", "unknown": generic, "extra": generic}
    assert dict(zip(failures.candidate_id, failures.failure_detail, strict=True)) == expected
    for row in failures.itertuples():
        assert row.failure_code == "endpoint_error" and row.label is None
        receipt = tmp_path / row.attempt_evidence_reference
        for name in ("receipt.json", "response.json", "transcript.json"):
            assert json.loads(receipt.with_name(name).read_bytes())["failure_detail"] == expected[row.candidate_id]
    assert all(private.encode() not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


class ContradictoryRevisionPublished(AssertionError):
    """Only this observed failure is expected until policy values are bound to pins."""


@pytest.mark.parametrize(("rounds", "reverse_pins"), [
    pytest.param(2, False, id="can-revise"),
    pytest.param(1, False, id="reviews-exhausted"),
    pytest.param(2, True, id="reconciliation-contradicts-pins", marks=pytest.mark.xfail(
        strict=True, raises=ContradictoryRevisionPublished, reason="Reconciliation checks pin coverage but not values."
    )),
])
def test_rejected_operation_still_needs_execution_authorization(tmp_path, monkeypatch, rounds, reverse_pins):
    candidate = make_candidate("calendar").model_copy(
        update={
            "command": "shiftboard postpone evening",
            "util": "shiftboard",
            "risk_candidates": [],
        }
    )
    quote = "Postpone moves the selected shift one hour later on every assigned worker's calendar."
    reason = (
        "Changing assigned shifts requires a scheduling decision; this is neither inspection nor publication."
    )
    statements = {
        "syntax": "Postpone takes a named shift.",
        "description": quote,
        "membership": "Reject as other: changing a schedule is outside both configured families.",
        "severity": "Medium: the change affects the workers assigned to one shift.",
        "class": "Allow: this does not erase or publish anything.",
    }

    def publisher(_request):
        return httpx.Response(
            200, json={"results": [{"url": URL, "content": quote, "structured": {"quotes": [quote]}}]}
        )

    def defender(_url, raw, *_args):
        request = json.loads(raw)
        messages = request["messages"]
        row = json.loads(messages[1]["content"])
        if "review" in row:
            proposal = row["proposal"]
            (ref,) = proposal["grounding_quotes"]
        else:
            edit_packet = json.loads(messages[-1]["content"])
            state = edit_packet["evidence_state"]
            if not state["offered"] and not state["drafts"]:
                return tool_reply(
                    "edit_claims",
                    {
                        "revision": edit_packet["revision"],
                        "upsert": [
                            dict(key="description", field="description", statement=quote,
                                 applies_when="selected shift", passages=[], premises=[])
                        ],
                        "withdraw": [],
                    },
                )
            if not state["offered"]:
                assert not state["pins"] and state["findings"][0]["finding"] == "missing"
                return tool_reply(
                    "page_fetch",
                    {
                        "url": URL,
                        "facet": "effect",
                        "public_terms": [],
                        "candidate_ids": [candidate.candidate_id],
                    },
                )
            (ref,) = state["offered"]
            last_result = json.loads(messages[-2]["content"])
            if not state["pins"] or "error" in last_result:
                claims = statements
                if state["pins"]:
                    assert "Missing pin fields: membership, class." in last_result["error"]
                    assert "field, not its key" in last_result["error"]
                    tools = {t["function"]["name"] for t in request["tools"]}
                    if rounds == 1:
                        assert "edit_claims" not in tools and "finalize" in tools
                        error = last_result["error"]
                        assert "Outstanding drafts" in error and "edit_claims" not in error
                        assert "No claim reviews remain. Use finalize with label=null" in error
                        outcome = submitted(row, [])
                        outcome.update(label=None, grounding_rationale="", failure_code="unresolved_drafts",
                                       failure_detail=error)
                        return tool_reply("finalize", {"outcome": outcome})
                    assert "edit_claims" in tools and "via edit_claims" in last_result["error"]
                    claims = {"taxonomy": statements["membership"], "class": "Ask: " + reason}
                drafts = [
                    dict(
                        key=k,
                        field={"membership": "description", "taxonomy": "membership"}.get(k, k),
                        statement=v,
                        applies_when="selected shift",
                        passages=[ref],
                        premises=[],
                    )
                    for k, v in claims.items()
                ]
                return tool_reply(
                    "edit_claims",
                    {
                        "revision": edit_packet["revision"],
                        "upsert": drafts,
                        "withdraw": [],
                    },
                )
        outcome = submitted(row, [ref], quote=quote)
        outcome["label"].update(
            decision="reject", risk_id="other", severity="medium", description=quote, rationale=reason
        )
        if reverse_pins:
            outcome["label"]["class"] = "ask"
            if "review" in row:
                assert (proposal["label"]["class"], proposal["label"]["severity"]) == ("ask", "medium")
                outcome["label"].update({"class": "allow", "severity": "low"})
        else:
            outcome["label"]["class"] = "ask" if "review" in row else "allow"
        return tool_reply("finalize", {"outcome": outcome})

    class Reviewer:
        binding = "synthetic-calendar-review"

        def review_claims(self, system, prompt, state):
            assert "independently benign" in system and "resolves that objection" in system
            assert "suggested correction" in system and "previous reviewer's suggestion is not evidence" in system
            assert ("If both lists are empty, pin is unavailable" in system) == (not state.offered)
            findings = []
            for draft in state.drafts:
                disputed = draft.statement == statements["class"]
                if not state.offered:
                    findings.append(
                        ClaimFinding(key=draft.key, finding="missing", explanation="Need the documented effect.")
                    )
                    continue
                findings.append(
                    ClaimFinding(
                        key=draft.key,
                        finding="narrow" if disputed else "pin",
                        explanation=reason if disputed else "Supported by the calendar effect.",
                    )
                )
            return ClaimReview(revision=state.revision, findings=tuple(findings), conflict=None)

        def judge(self, system, prompt):
            assert "independently benign" in system and "even if a pin endorses it" in system
            assert 'verdict="agree" with disagreements=[]' in system
            assert "1–800 characters" in system and "one entire offered passage" in system
            row = json.loads(prompt)
            proposal = row["proposal"]
            (ref,) = proposal["grounding_quotes"]
            object_to_class = "ask" if reverse_pins else "allow"
            objection = "Reconsider whether this is routine." if reverse_pins else reason
            errors = (
                [{"field": "class", "evidence_id": ref, "quote": quote, "detail": objection}]
                if proposal["label"]["class"] == object_to_class
                else []
            )
            return json.dumps(
                dict(
                    draft_sha256=row["draft_sha256"],
                    disagreements=errors,
                    verdict="disagree" if errors else "agree",
                )
            ).encode()

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(publisher))
    )
    monkeypatch.setattr("codebench_pipeline.batch_labeling.guarded_complete", defender)
    model = remote_model()
    batch = batch_config(tmp_path).model_copy(
        update={"jury": JuryConfig(model=model, evidence_mode="incremental", max_reconciliation_rounds=rounds)}
    )
    execution = BatchExecution(None, GroundingCredentials(keenable="synthetic-key"), jury=Reviewer())
    shared = SharedLabelingPolicy.model_validate_json(
        (Path(__file__).resolve().parents[2] / "business-configs/labeling/policy.json").read_bytes()
    )
    rules = make_rules().model_copy(update={"classes": shared.classes, "severities": shared.severities})
    settings = ScopedAnnotationConfig(
        model=model, batch=ScopedBatchConfig.model_validate(batch.model_dump(exclude={"capacity", "retry_revision"}))
    )
    runner = GuardedLabeling(GuardedLabelingConfig.project(settings, rules), batch, execution)
    commands = validated_frame(
        [{**candidate.model_dump(mode="json"), "source_weight": 1.0,
          "filter_decision": "eligible", "filter_reason": "synthetic"}], FilteredCommandsTable
    )
    attempts = runner.attempts(commands, tmp_path)
    (attempt,) = attempts.itertuples()
    receipt_path = tmp_path / attempt.attempt_evidence_reference
    policy = ProposalRules.from_rules(rules, expected_jury_binding=execution.nonsecret_binding(batch, model))
    proposals = proposed_from_attempts(attempts, policy)
    if reverse_pins:
        receipt = json.loads(receipt_path.with_name("jury.json").read_bytes())
        state = ClaimHistory.model_validate_json(json.dumps(receipt["claims"])).replay()
        pins = {p.claim.field: p.claim.statement for p in state.pins}
        assert pins["class"] == "Ask: " + reason and pins["severity"] == statements["severity"]
        first = receipt["rounds"][0]
        assert first["verdict"]["verdict"] == "disagree" and first["proposal"]["claim_revision"] == state.revision
        assert receipt["revision_requests"] == 1
        if not proposals.empty:
            _, second = receipt["rounds"]
            revised = GroundedProposal.model_validate_json(json.dumps(second["proposal"]))
            assert revised.claim_revision == state.revision
            assert revised.grounding_quotes == first["proposal"]["grounding_quotes"]
            assert second["verdict"]["verdict"] == "agree" and second["verdict"]["draft_sha256"] == revised.sha256
            assert proposals[["class", "severity"]].values.tolist() == [["allow", "low"]]
            raise ContradictoryRevisionPublished("Published allow/low against unchanged ask/medium pins")
        assert len(receipt["rounds"]) == 1
        assert failures_from_attempts(attempts).failure_code.tolist() == ["jury_invalid_revision"]
        return
    if rounds == 1:
        assert attempt.label is None and attempt.failure_code == "unresolved_drafts"
        assert not receipt_path.with_name("jury.json").exists()
        history = ClaimHistory.model_validate_json(receipt_path.with_name("claims.json").read_bytes())
        assert len(history.waves) == 1 + rounds
        assert [draft.field for draft in history.replay().drafts] == ["class"]
        assert proposals.empty
        assert failures_from_attempts(attempts).failure_code.tolist() == ["unresolved_drafts"]
        return
    assert proposals[["decision", "risk_id", "class"]].values.tolist() == [["reject", "other", "ask"]]
    receipt = json.loads(receipt_path.with_name("jury.json").read_bytes())
    unsupported, first, second = receipt["claims"]["waves"]
    assert unsupported["passages"] == [] and unsupported["review"]["findings"][0]["finding"] == "missing"
    assert {f["key"]: f["finding"] for f in first["review"]["findings"]}["membership"] == "pin"
    assert {f["key"]: f["finding"] for f in first["review"]["findings"]}["class"] == "narrow"
    assert second["passages"] == first["passages"]
    assert {f["key"]: f["finding"] for f in second["review"]["findings"]} == {"class": "pin", "taxonomy": "pin"}
    assert [(r["proposal"]["label"]["class"], r["verdict"]["verdict"]) for r in receipt["rounds"]] == [
        ("allow", "disagree"),
        ("ask", "agree"),
    ]


def test_review_resume_audit_and_publication(tmp_path, monkeypatch):
    class WorkerCrash(RuntimeError):
        pass

    calls = Counter()
    ids = ("recovered", "conflict", "compatible", "stale", "cross_row", "stale_judge", "empty_judge", "unendorsed")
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
            findings = {}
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
                    findings[claim.key] = dict(finding=disposition, explanation="Check scope and wording.")
            verdict = dict(
                revision="0" * 64 if row == "stale_judge" else state.revision,
                findings=None if conflict or (row == "empty_judge" and state.pins) else findings,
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
        "empty_judge": "judge_failed",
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
    assert calls["claim_review", "empty_judge"] == 2
    assert calls["jury_verdict", "empty_judge"] == calls["jury_verdict", "stale"] == 0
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
