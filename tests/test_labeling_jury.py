import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import (
    QUOTE,
    URL,
    batch_config,
    live_mcp_fixture,
    make_candidate,
    make_rules,
    remote_model,
    row_retrieval,
    submitted,
    tool_reply,
)

from codebench_pipeline.batch_labeling import LabelingGeneration, prepare_batch_rows, run_prepared_batches
from codebench_pipeline.batch_labeling_config import JuryConfig
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_completion import BatchExecution
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import HTTPResponse

_OBJECT = TypeAdapter(dict[str, JsonValue])
_MESSAGES = TypeAdapter(list[dict[str, JsonValue]])
_TEXT = TypeAdapter(str)


def _fields(value: JsonValue, *keys: str) -> dict[str, JsonValue]:
    for key in keys:
        value = _OBJECT.validate_python(value)[key]
    return _OBJECT.validate_python(value)


class JuryWire:
    binding = "test-independent-judge"

    def __init__(self, verdicts: Sequence[str]) -> None:
        self.verdicts = iter(verdicts)
        self.drafts: list[dict[str, JsonValue]] = []

    def judge(self, system: str, prompt: str) -> bytes:
        draft = _OBJECT.validate_json(prompt)
        self.drafts.append(draft)
        verdict = next(self.verdicts)
        if verdict == "timeout":
            raise TimeoutError("synthetic judge timeout")
        identity = next(iter(_fields(draft, "proposal", "grounding_quotes")))
        return json.dumps(
            {
                "draft_sha256": "f" * 64 if verdict == "stale" else draft["draft_sha256"],
                "verdict": "agree" if verdict == "stale" else verdict,
                "disagreements": [
                    {
                        "field": "description",
                        "detail": "The manual describes an inspection operation, not a mutation.",
                        "evidence_id": identity,
                        "quote": QUOTE,
                    }
                ]
                if verdict == "disagree"
                else [],
            }
        ).encode()


class LabelingJuryTests(TestCase):
    def test_native_path_judges_rejections_and_requires_agreement_on_every_valid_revision(self) -> None:
        cases: tuple[tuple[str, int | None, tuple[str, ...], bool, str, list[str | None], int], ...] = (
            ("disabled", None, (), False, "success", [], 0),
            ("reject", 0, ("agree",), False, "success", ["agree"], 0),
            ("zero", 0, ("disagree",), False, "jury_unresolved", ["disagree"], 0),
            ("exhausted", 1, ("disagree", "disagree"), False, "jury_unresolved", ["disagree", "disagree"], 1),
            ("revised", 1, ("disagree", "agree"), False, "success", ["disagree", "agree"], 1),
            ("bad_quote", 1, ("disagree",), True, "jury_invalid_revision", ["disagree"], 1),
            ("stale", 1, ("stale",), False, "jury_invalid_verdict", [None], 0),
            ("timeout", 1, ("timeout",), False, "jury_judge_failed", [None], 0),
        )
        with TemporaryDirectory() as temporary:
            for name, limit, decisions, bad_quote, expected, verdicts, revisions in cases:
                with self.subTest(name=name):
                    target = Path(temporary) / name
                    candidate = make_candidate(name)
                    adapter = JuryWire(decisions)
                    judge = ModelConfig(provider="native", model="independent/model")
                    config = batch_config(target).model_copy(
                        update={
                            "maximum_grounding_turns": 2,
                            "jury": JuryConfig(model=judge, max_reconciliation_rounds=limit)
                            if limit is not None
                            else None,
                        }
                    )
                    evidence_id = ""
                    proposal: dict[str, JsonValue] = {}
                    revised = 0
                    rules, model = make_rules(), remote_model()
                    execution = BatchExecution(
                        None,
                        GroundingCredentials(keenable="fixture-jury-key"),
                        jury=adapter if limit is not None else None,
                    )
                    generation = LabelingGeneration(
                        LabelingCheckpointCache(target / "cache", target), "a" * 64
                    )
                    prepared = prepare_batch_rows(
                        [candidate],
                        rules,
                        model,
                        config,
                        implementation="fixture",
                        execution_binding=execution.nonsecret_binding(config, model),
                    )

                    def relay(_url: str, body: bytes, *_args: object) -> HTTPResponse:
                        nonlocal revised, evidence_id, proposal
                        payload = _OBJECT.validate_json(body)
                        if (
                            payload["parallel_tool_calls"] is False
                            and "Reconcile the current grounded draft" in body.decode()
                        ):
                            revised += 1
                            label = _fields(proposal, "label")
                            return tool_reply(
                                "finalize",
                                {
                                    "outcome": {
                                        **proposal,
                                        "label": {**label, "description": "Inspect the documented state."},
                                        "grounding_quotes": {
                                            evidence_id: "invented quote" if bad_quote else QUOTE
                                        },
                                    }
                                },
                            )
                        messages = _MESSAGES.validate_python(payload["messages"])
                        row = _OBJECT.validate_json(_TEXT.validate_python(messages[1]["content"]))
                        results = [
                            _OBJECT.validate_json(_TEXT.validate_python(msg["content"]))
                            for msg in messages
                            if msg["role"] == "tool"
                        ]
                        if len(results) < 2:
                            return row_retrieval(body)
                        evidence_id = _TEXT.validate_python(_fields(results[1], "page", "evidence_ids")[name])
                        proposal = submitted(row, [evidence_id])
                        if name == "reject":
                            proposal["label"] = {**_fields(proposal, "label"), "decision": "reject"}
                        return tool_reply("finalize", {"outcome": proposal})

                    with (
                        live_mcp_fixture({URL: QUOTE}),
                        patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=relay),
                    ):
                        (attempt,) = run_prepared_batches(
                            [candidate],
                            prepared,
                            rules,
                            model,
                            config,
                            target,
                            execution,
                            1_048_576,
                            generation,
                        )
                    self.assertEqual(
                        attempt.status if attempt.label is not None else attempt.failure_code, expected
                    )
                    self.assertEqual(revised, revisions)
                    receipt_path = (target / attempt.attempt_evidence_reference).with_name("jury.json")
                    if limit is None:
                        self.assertFalse(receipt_path.exists())
                        self.assertEqual(adapter.drafts, [])
                        continue
                    receipt = JuryReceipt.model_validate_json(receipt_path.read_bytes())
                    (initial_path,) = (target / "batches").glob("*/initial-attempt.json")
                    initial = LabelingAttempt.model_validate_json(initial_path.read_bytes())
                    self.assertEqual(initial.label, receipt.rounds[0].proposal.label)
                    self.assertEqual(initial.row_input_fingerprint, attempt.row_input_fingerprint)
                    self.assertEqual(receipt.revision_requests, revisions)
                    self.assertEqual(
                        [r.verdict.verdict if r.verdict else None for r in receipt.rounds], verdicts
                    )
                    self.assertEqual(
                        receipt.rounds[0].proposal.label.description,
                        _fields(proposal, "label")["description"],
                    )
                    self.assertEqual(receipt.row_input_fingerprint, attempt.row_input_fingerprint)
                    with patch("codebench_pipeline.batch_labeling.guarded_complete") as replay_wire:
                        replay_dir = target / "replay"
                        (replayed,) = run_prepared_batches(
                            [candidate],
                            prepared,
                            rules,
                            model,
                            config,
                            replay_dir,
                            execution,
                            1_048_576,
                            generation,
                        )
                        replay_wire.assert_not_called()
                    self.assertEqual(replayed, attempt)
                    replay_receipt = (replay_dir / replayed.attempt_evidence_reference).with_name("jury.json")
                    self.assertEqual(replay_receipt.read_bytes(), receipt_path.read_bytes())
                    if name == "reject":
                        self.assertEqual(receipt.rounds[0].proposal.label.decision, "reject")
                    if name == "revised":
                        self.assertEqual(receipt.rounds[-1].proposal.label, attempt.label)
                        self.assertEqual(
                            receipt.rounds[-1].proposal.label.description, "Inspect the documented state."
                        )
