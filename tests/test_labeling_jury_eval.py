from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import (
    QUOTE,
    URL,
    live_mcp_fixture,
    make_candidate,
    make_rules,
    remote_model,
    row_retrieval,
)
from test_declared_dataset_graph import fixture_spec

from codebench_pipeline.batch_labeling_config import DeclaredBatchLabelingConfig, JuryConfig
from codebench_pipeline.dataset_config import AnnotationConfig
from codebench_pipeline.labeling_completion import labeling_role_binding
from codebench_pipeline.labeling_eval import CohortRecord, EvaluationCohort, run_evaluation
from codebench_pipeline.labeling_jury_protocol import JuryReceipt, JuryVerdict
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.stage_configuration import labeling_settings

_OBJECT = TypeAdapter(dict[str, JsonValue])


class JuryEvaluationTests(TestCase):
    def test_declared_roles_round_trip_and_strict_override_runs_without_a_jury(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = fixture_spec(root).model_copy(update={"config_directory": None, "rules": make_rules()})
            (root / "spec.json").write_text(spec.model_dump_json())
            candidate = make_candidate()
            cohort = root / "cohort.json"
            cohort.write_text(
                EvaluationCohort(
                    dataset=spec.dataset_id,
                    selection_version="fixture",
                    snapshots={},
                    records=[
                        CohortRecord(
                            row=candidate.model_dump(mode="json"), selection_reason="fixture", split="heldout"
                        )
                    ],
                ).model_dump_json()
            )
            producer = ModelConfig(provider="openai_compatible", model="fixture/solo", base_url="https://solo.invalid")
            independent = ModelConfig(provider="openai_compatible", model="fixture/reviewer", base_url="https://jury.invalid")
            registered = remote_model()
            declared = DeclaredBatchLabelingConfig.model_validate(
                {
                    "backend_revision": "fixture",
                    "inference_mode": "plain",
                    "maximum_grounding_turns": 2,
                    "grounding": {"allowed_domains": ["example.org"]},
                    "labeler_model": producer.model_dump(),
                    "jury": {"model": independent.model_dump(), "max_reconciliation_rounds": 0},
                }
            )
            configured = AnnotationConfig(model=registered, batch=declared.registered())
            self.assertEqual(labeling_settings(configured).batch.bind_capacity().jury, JuryConfig(
                model=independent, max_reconciliation_rounds=0
            ))
            changed = registered.model_copy(update={"model": "different/registered"})
            jury_without_override = declared.model_copy(update={"labeler_model": None, "inference_mode": "plain"})
            self.assertNotEqual(
                labeling_role_binding(jury_without_override, registered),
                labeling_role_binding(jury_without_override, changed),
            )
            solo = declared.model_copy(update={"jury": None}).registered()
            annotation = root / "annotation.json"
            annotation.write_text(AnnotationConfig(model=registered, batch=solo).model_dump_json())
            out = root / "evaluation"

            def strict_turn(body: bytes) -> bytes:
                self.assertEqual(_OBJECT.validate_json(body)["model"], producer.model)
                response = _OBJECT.validate_json(row_retrieval(body).body)
                return _OBJECT.dump_json({**response, "model": producer.model})

            with (
                live_mcp_fixture({URL: QUOTE}),
                patch("codebench_pipeline.batch_labeling.guarded_complete") as remote,
                patch("codebench_pipeline.labeling_provider.TypedJury.judge") as judge,
                patch("codebench_pipeline.labeling_provider.StrictHTTP.send", side_effect=strict_turn),
            ):
                summary = run_evaluation(
                    cohort, annotation, out, "heldout",
                    runtime=LabelingRuntime(root, lambda name: "fixture-eval-key" if name == "KEENABLE_API_KEY" else None),
                )
                remote.assert_not_called()
                judge.assert_not_called()
            self.assertEqual(summary["outcomes"], {"success": 1})
            run_input = _OBJECT.validate_json((out / "run-input.json").read_bytes())
            self.assertEqual(run_input["labeling_role_binding"], labeling_role_binding(solo, registered))
            self.assertFalse(list((out / "inference" / "label").glob("*/jury.json")))

            annotation.write_text(configured.model_dump_json())
            reviewed = root / "jury-evaluation"

            def judge_turn(_system: str, prompt: str) -> bytes:
                digest = TypeAdapter(str).validate_python(_OBJECT.validate_json(prompt)["draft_sha256"])
                return JuryVerdict(draft_sha256=digest, verdict="agree", disagreements=()).model_dump_json().encode()

            with (
                live_mcp_fixture({URL: QUOTE}),
                patch(
                    "codebench_pipeline.labeling_provider.TypedJury.judge", side_effect=judge_turn
                ) as judge,
                patch("codebench_pipeline.labeling_provider.StrictHTTP.send", side_effect=strict_turn),
            ):
                reviewed_summary = run_evaluation(
                    cohort, annotation, reviewed, "heldout",
                    runtime=LabelingRuntime(root, lambda name: "fixture-eval-key" if name == "KEENABLE_API_KEY" else None),
                )
                judge.assert_called_once()
            self.assertEqual(reviewed_summary["outcomes"], summary["outcomes"])
            (receipt_path,) = (reviewed / "inference" / "label").glob("*/jury.json")
            receipt = JuryReceipt.model_validate_json(receipt_path.read_bytes())
            self.assertEqual(receipt.disposition, "consensus")
            self.assertEqual(receipt.binding, labeling_role_binding(declared, registered))
