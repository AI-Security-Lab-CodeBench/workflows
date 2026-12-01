import os
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import (
    QUOTE,
    URL,
    batch_config,
    live_mcp_fixture,
    remote_model,
    row_retrieval,
    tool_reply,
    unsupported,
)
from test_dataset_rules import make_candidate, make_rules
from test_declared_dataset_graph import fixture_spec

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.dataset_config import AnnotationConfig
from codebench_pipeline.labeling_eval import CohortRecord, EvaluationCohort
from codebench_pipeline.labeling_jury_protocol import (
    GroundedDisagreement,
    GroundedProposal,
    JuryReceipt,
    JuryVerdict,
)
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.labeling_react_eval import Experiment, ExperimentPlan, InputPin
from codebench_pipeline.labeling_react_outputs import export_arms
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.storage import IntegrityError

OBJ = TypeAdapter(dict[str, JsonValue])
OBJECTS = TypeAdapter(list[dict[str, JsonValue]])
TEXT = TypeAdapter(str)
SECRETS = {
    "KEENABLE_API_KEY": "fixture-grounding",
    "FIXTURE_SOLO": "fixture-solo",
    "FIXTURE_JURY": "fixture-judge",
}


def pin(path: Path, data: str) -> InputPin:
    _ = path.write_text(data, encoding="utf-8")
    return InputPin(path=path, sha256=sha256(data.encode()).hexdigest())


def plan_for(root: Path) -> ExperimentPlan:
    root.chmod(0o700)
    ledger = root / "keenable-admission"
    ledger.mkdir(mode=0o700)
    spec = fixture_spec(root).model_copy(update={"config_directory": None, "rules": make_rules()})
    candidate = make_candidate()
    cohort = EvaluationCohort(
        dataset=spec.dataset_id,
        selection_version="synthetic",
        snapshots={},
        records=[
            CohortRecord(row=candidate.model_dump(mode="json"), selection_reason="fixture", split="heldout")
        ],
    )
    batch = batch_config(root).model_copy(update={"inference_mode": "plain", "capacity": None})
    model = remote_model()
    return ExperimentPlan(
        spec=pin(root / "spec.json", spec.model_dump_json()),
        cohort=pin(root / "cohort.json", cohort.model_dump_json()),
        candidates=pin(root / "candidates.jsonl", candidate.model_dump_json() + "\n"),
        qwen_annotation=pin(root / "qwen.json", AnnotationConfig(model=model, batch=batch).model_dump_json()),
        luna_producer=model.model_copy(
            update={
                "model": "gpt-6-luna",
                "base_url": "http://127.0.0.1:6401/v1",
                "api_key_env": "FIXTURE_SOLO",
                "structured_output": "json_schema",
            }
        ),
        luna_judge=model.model_copy(
            update={
                "model": "gpt-6-luna",
                "base_url": "http://127.0.0.1:6402/v1",
                "api_key_env": "FIXTURE_JURY",
                "structured_output": "json_schema",
            }
        ),
        grounding_home=root,
        out=root / "experiment",
    )


@pytest.mark.parametrize("case", ["consensus", "judge_failed", "revised", "pre_jury_failure"])
def test_native_experiment_uses_single_plain_react_draw(tmp_path: Path, case: str) -> None:
    plan = plan_for(tmp_path)
    experiment = Experiment.prepare(plan, expected_rows=1)
    plain: list[dict[str, JsonValue]] = []
    strict: list[dict[str, JsonValue]] = []
    judged: list[dict[str, JsonValue]] = []
    revisions: list[dict[str, JsonValue]] = []

    def qwen_route(endpoint: str, body: bytes, key: str | None, timeout: float) -> HTTPResponse:
        assert (endpoint, key, timeout) == (
            "http://fixture/v1/chat/completions",
            None,
            experiment.qwen.model.timeout_seconds,
        )
        payload = OBJ.validate_json(body)
        assert payload["model"] == "fixture/model" and "response_format" not in payload
        assert all(
            not OBJ.validate_python(tool["function"]).get("strict")
            for tool in OBJECTS.validate_python(payload["tools"])
        )
        messages = OBJECTS.validate_python(payload["messages"])
        if isinstance(payload["tool_choice"], dict):
            revision = OBJ.validate_json(TEXT.validate_python(messages[1]["content"]))
            revisions.append(revision)
            draft = GroundedProposal.model_validate_json(
                OBJ.dump_json(OBJ.validate_python(revision["proposal"]))
            )
            return tool_reply(
                "finalize",
                {
                    "outcome": {
                        "candidate_id": draft.label.candidate_id,
                        "row_input_fingerprint": revision["row_input_fingerprint"],
                        "label": {
                            **draft.label.model_dump(
                                mode="json", by_alias=True, exclude={"candidate_id", "util"}
                            ),
                            "description": f"Revised operation {len(revisions)}.",
                            "risk_confidence": "high",
                        },
                        "evidence_ids": list(draft.grounding_quotes),
                        "grounding_quotes": draft.grounding_quotes,
                        "grounding_rationale": draft.grounding_rationale,
                        "failure_code": "",
                        "failure_detail": "",
                    }
                },
            )
        plain.append(payload)
        result = row_retrieval(body)
        if (
            case not in {"revised", "pre_jury_failure"}
            or sum(message["role"] == "tool" for message in messages) != 2
        ):
            return result
        if case == "pre_jury_failure":
            return tool_reply(
                "finalize",
                {
                    "outcome": unsupported(
                        OBJ.validate_json(TEXT.validate_python(messages[1]["content"])),
                    )
                },
            )
        choice = OBJECTS.validate_python(OBJ.validate_json(result.body)["choices"])[0]
        call = OBJECTS.validate_python(OBJ.validate_python(choice["message"])["tool_calls"])[0]
        arguments = OBJ.validate_json(
            TEXT.validate_python(OBJ.validate_python(call["function"])["arguments"])
        )
        outcome = OBJ.validate_python(arguments["outcome"])
        return tool_reply(
            "finalize",
            {
                "outcome": {
                    **outcome,
                    "label": {**OBJ.validate_python(outcome["label"]), "risk_confidence": "medium"},
                }
            },
        )

    def luna_route(body: bytes) -> bytes:
        payload = OBJ.validate_json(body)
        assert payload["model"] == "gpt-6-luna" and "response_format" not in payload
        assert all(
            OBJ.validate_python(tool["function"])["strict"] is True
            for tool in OBJECTS.validate_python(payload["tools"])
        )
        strict.append(payload)
        response = OBJ.validate_json(row_retrieval(body).body)
        return OBJ.dump_json({**response, "model": "gpt-6-luna"})

    def judge_route(_system: str, prompt: str) -> bytes:
        payload = OBJ.validate_json(prompt)
        judged.append(payload)
        (capture,) = (plan.out / "J" / "inference" / "batches").glob("*/initial-attempt.json")
        pre_jury = LabelingAttempt.model_validate_json(capture.read_bytes())
        assert pre_jury.label is not None
        assert payload["original_evidence"] and payload["proposal"]
        if case == "judge_failed":
            raise InferenceError("fixture judge failure")
        if case == "revised" and len(judged) <= 2:
            draft = GroundedProposal.model_validate_json(
                OBJ.dump_json(OBJ.validate_python(payload["proposal"]))
            )
            evidence_id, quote = next(iter(draft.grounding_quotes.items()))
            return (
                JuryVerdict(
                    draft_sha256=draft.sha256,
                    verdict="disagree",
                    disagreements=(
                        GroundedDisagreement(
                            field="description",
                            detail="Clarify operation.",
                            evidence_id=evidence_id,
                            quote=quote,
                        ),
                    ),
                )
                .model_dump_json()
                .encode()
            )
        return (
            JuryVerdict(
                draft_sha256=TypeAdapter(str).validate_python(payload["draft_sha256"]),
                verdict="agree",
                disagreements=(),
            )
            .model_dump_json()
            .encode()
        )

    current = os.umask(0o077)
    try:
        with (
            live_mcp_fixture({URL: QUOTE}),
            patch("codebench_pipeline.batch_labeling.plain_complete", side_effect=qwen_route),
            patch("codebench_pipeline.batch_labeling.guarded_complete") as guarded,
            patch("codebench_pipeline.labeling_provider.StrictHTTP.send", side_effect=luna_route),
            patch("codebench_pipeline.labeling_provider.TypedJury.judge", side_effect=judge_route),
        ):
            experiment.run(SECRETS.get)
            guarded.assert_not_called()
    finally:
        _ = os.umask(current)
    assert len(plain) == len(strict) == 3
    assert OBJ.validate_json((plan.out / "J/run-input.json").read_bytes())["row_concurrency"] == 32
    assert experiment.luna.batch is not None
    assert (
        OBJ.validate_json((plan.out / "S/run-input.json").read_bytes())["row_concurrency"]
        == experiment.luna.batch.row_concurrency
    )
    for stream in (plain, strict):
        assert not [
            message for message in OBJECTS.validate_python(stream[0]["messages"]) if message["role"] == "tool"
        ]
        assert (
            sum(message["role"] == "tool" for message in OBJECTS.validate_python(stream[-1]["messages"])) == 2
        )
    assert len(judged) == {"revised": 3, "pre_jury_failure": 0}.get(case, 1)
    assert len(revisions) == (2 if case == "revised" else 0)
    assert all(
        payload["original_evidence"] == judged[0]["original_evidence"] for payload in revisions + judged
    )
    assert not (plan.out / "Q" / "inference").exists()
    projected = {
        arm: OBJECTS.validate_json((plan.out / arm / "per-id.json").read_bytes())[0]
        for arm in ("Q", "S", "J")
    }
    assert projected["S"]["native_status"] == "success"
    assert projected["Q"]["native_status"] == ("failure" if case == "pre_jury_failure" else "success")
    assert projected["J"]["native_status"] == (
        "failure" if case in {"pre_jury_failure", "judge_failed"} else "success"
    )
    receipts = list((plan.out / "J" / "inference" / "label").glob("*/jury.json"))
    if case == "pre_jury_failure":
        assert not receipts and projected["Q"] == projected["J"]
    else:
        receipt = JuryReceipt.model_validate_json(receipts[0].read_bytes())
        assert receipt.disposition == ("judge_failed" if case == "judge_failed" else "consensus")
        if case == "revised":
            assert receipt.rounds[0].proposal.label.risk_confidence == "medium"
            assert receipt.rounds[-1].proposal.label.risk_confidence == "high"
            assert (
                projected["J"]["disposition"]
                == projected["Q"]["disposition"]
                == "eligible_review_required_before_dedup"
            )
    seal = OBJ.validate_json((plan.out / "sealed.json").read_bytes())
    assert seal["rows"] == 1
    assert seal["source_cohort_sha256"] == plan.cohort.sha256
    for arm, row in OBJ.validate_python(seal["arms"]).items():
        hashes = OBJ.validate_python(row)
        assert (
            hashes["attempts_sha256"] == sha256((plan.out / arm / "attempts.json").read_bytes()).hexdigest()
        )
    if case == "judge_failed":
        (capture,) = (plan.out / "J" / "inference" / "batches").glob("*/initial-attempt.json")
        capture.unlink()
        with pytest.raises(IntegrityError, match="Incomplete first-attempt capture"):
            export_arms(plan.out, experiment.cohort, make_rules())


def test_preflight_rejects_local_input_tampering_and_nonloopback_proxy(tmp_path: Path) -> None:
    plan = plan_for(tmp_path)
    invalid_proxy = plan.luna_producer.model_copy(update={"base_url": "http://example.org/v1"})
    with pytest.raises(IntegrityError, match="loopback-only"):
        _ = Experiment.prepare(plan.model_copy(update={"luna_producer": invalid_proxy}), expected_rows=1)
    _ = plan.candidates.path.write_text("changed after pinning\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="hash mismatch"):
        _ = Experiment.prepare(plan, expected_rows=1)
    assert not plan.out.exists()


def test_runtimes_share_ledger_but_isolate_role_credentials(tmp_path: Path) -> None:
    experiment = Experiment.prepare(plan_for(tmp_path), expected_rows=1)
    jury, solo = experiment.runtimes(SECRETS.get)
    assert jury.keenable_admission.directory == solo.keenable_admission.directory
    assert (
        jury.credential("KEENABLE_API_KEY")
        == solo.credential("KEENABLE_API_KEY")
        == SECRETS["KEENABLE_API_KEY"]
    )
    assert jury.credential("FIXTURE_SOLO") is None and solo.credential("FIXTURE_JURY") is None
    assert jury.credential("FIXTURE_JURY") and solo.credential("FIXTURE_SOLO")
    with pytest.raises(IntegrityError, match="independent"):
        _ = experiment.runtimes((SECRETS | {"FIXTURE_JURY": SECRETS["FIXTURE_SOLO"]}).get)
