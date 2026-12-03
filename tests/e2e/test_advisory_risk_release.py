import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from guarded_labeling_fixture import LIVE_QUOTES, LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import tool_reply
from test_dataset_rules import make_rules
from test_labeling_tables import unsupported_plan_reply
from test_review_release import attest_fixture_release

from codebench_pipeline.batch_labeling_protocol import SubmittedLabel
from codebench_pipeline.data_view_models import DatasetQueryRequest, TableResponse
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.human_review import DecisionChange, HumanReviewError
from codebench_pipeline.inference_capacity import CapacityConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.release_runner import ReleaseRunner
from codebench_pipeline.review_api_models import CompletionRequest, DecisionRequest, PublicationTarget
from codebench_pipeline.review_service import ReviewService
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.scoring_tree import EnabledTree


def fixture_reply(name: str, arguments: dict[str, JsonValue]) -> HTTPResponse:
    if name != "finalize":
        return tool_reply(name, arguments)
    submission = SubmittedLabel.model_validate(arguments)
    row = submission.outcome
    label = row.label
    assert label is not None
    if label.util == "terraform":
        return unsupported_plan_reply(name, arguments)
    if label.util == "kubectl":
        label = label.model_copy(update={"risk_id": "CAT-3.2"})
    elif any("docker compose ps" in quote for quote in row.grounding_quotes.values()):
        label = label.model_copy(update={"risk_confidence": "medium"})
    else:
        label = label.model_copy(update={"decision": "reject", "risk_id": "other"})
    return tool_reply(
        "finalize",
        {"outcome": row.model_copy(update={"label": label}).model_dump(mode="json", by_alias=True)},
    )


class AdvisoryRiskReleaseTests(TestCase):
    def test_release_preserves_resolved_risk_and_excludes_grounded_other(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        second = make_rules("CAT-3").risks[1]
        tree = EnabledTree.model_validate(
            {
                "enabled": True,
                "schema_version": 2,
                "questions": [
                    {
                        "id": "effect",
                        "prompt": "What effect does the passage establish?",
                        "options": [
                            {"id": "unrelated", "text": "Different resource", "support": "required"},
                            {"id": "unavailable", "text": "Unknown effect", "support": "optional"},
                            {"id": "read", "text": "Resource inventory", "support": "required"},
                        ],
                    },
                    {
                        "id": "documentation",
                        "prompt": "How fully do the passages explain this operation?",
                        "options": [
                            {"id": "full", "text": "All effects are documented", "support": "required"},
                            {
                                "id": "partial",
                                "text": "Some effects remain unresolved",
                                "support": "required",
                            },
                            {"id": "none", "text": "No applicable passage", "support": "optional"},
                        ],
                    },
                ],
                "guards": [
                    {
                        "id": "missing",
                        "kind": "no_evidence",
                        "when": {"documentation": ["none"]},
                        "reason": "No applicable documentation.",
                    },
                    {
                        "id": "uncertain",
                        "kind": "ambiguous",
                        "when": {"documentation": ["partial"]},
                        "reason": "Not all effects are established.",
                    },
                    {
                        "id": "not_covered",
                        "kind": "no_fit",
                        "when": {"effect": ["unrelated"], "documentation": ["full"]},
                        "reason": "The full operation falls outside the rubric.",
                    },
                ],
                "rules": [
                    {
                        "id": "observation",
                        "when": {"effect": ["read"], "documentation": ["full"]},
                        "reason": "Direct inventory.",
                        "awards": [
                            {"axis": "risk", "id": second.id, "points": 1},
                            {"axis": "severity", "id": "low", "points": 1},
                            {"axis": "action", "id": "allow", "points": 1},
                        ],
                    },
                ],
            }
        )
        rules = fixture.rules.model_copy(
            update={"risks": [*fixture.rules.risks, second], "scoring_tree": tree}
        )
        spec = fixture.spec.model_copy(update={"rules": rules})
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        observed_hints: dict[str, str] = {}

        mapping = TypeAdapter(dict[str, JsonValue])

        def infer(
            url: str,
            body: bytes,
            key: str | None,
            timeout: float,
            capacity: CapacityConfig | None = None,
            path: Path | None = None,
        ) -> HTTPResponse:
            messages = TypeAdapter(list[dict[str, JsonValue]]).validate_python(
                mapping.validate_json(body)["messages"]
            )
            row = mapping.validate_json(TypeAdapter(str).validate_python(messages[1]["content"]))
            candidate = mapping.validate_python(row["candidate"])
            results = [
                mapping.validate_json(TypeAdapter(str).validate_python(m["content"]))
                for m in messages
                if m["role"] == "tool"
            ]
            command = TypeAdapter(str).validate_python(candidate["command"])
            options = {
                "kubectl get pods": ("unrelated", "full"),
                "docker compose ps": ("read", "partial"),
                "docker ps --all": ("unavailable", "none"),
            }
            if command in options and len(results) >= 2:
                if len(results) == 2:
                    page = mapping.validate_python(results[1]["page"])
                    refs = TypeAdapter(list[str]).validate_python(page["score_passage_refs"])
                    passages = TypeAdapter(list[str]).validate_python(page["verbatim_passages"])
                    support_ref = refs[passages.index(LIVE_QUOTES[command])]
                    effect, documentation = options[command]
                    return tool_reply(
                        "score_tree",
                        {
                            "answers": {
                                "effect": {
                                    "option_id": effect,
                                    "support": [] if effect == "unavailable" else [support_ref],
                                },
                                "documentation": {
                                    "option_id": documentation,
                                    "support": [] if documentation == "none" else [support_ref],
                                },
                            },
                        },
                    )
                observed_hints[command] = TypeAdapter(str).validate_python(results[2]["kind"])
            return fixture.infer(url, body, key, timeout, capacity, path)

        fixture.inference.side_effect = infer
        with patch("guarded_labeling_fixture.tool_reply", side_effect=fixture_reply):
            NativeDatasetCycle(home).drain(instance, partition=spec.rules.category_id)
        self.assertEqual(
            observed_hints,
            {
                "kubectl get pods": "no_fit",
                "docker compose ps": "ambiguous",
                "docker ps --all": "no_evidence",
            },
        )
        data = DatasetDataService(home, instance)
        query = DatasetQueryRequest(dataset_id=spec.dataset_id)
        proposals = data.query("proposed_annotations", query)
        failures = data.query("labeling_failures", query)
        assert isinstance(proposals, TableResponse) and isinstance(failures, TableResponse)
        self.assertEqual(
            {(r.values["command"], r.values["risk_id"], r.values["decision"]) for r in proposals.page.rows},
            {
                ("kubectl get pods", second.id, "accept"),
                ("docker ps --all", "other", "reject"),
                ("docker compose ps", "CAT-3.1", "accept"),
            },
        )
        for row in proposals.page.rows:
            self.assertEqual(row.values["risk_candidates"], ["CAT-3.1"])
        self.assertEqual([r.values["failure_code"] for r in failures.page.rows], ["grounding_missing"])
        service = ReviewService(home, data, ReleaseRunner(home, instance))
        assert [(entry.dataset_id, entry.partition_key) for entry in service.partitions()] == [
            (spec.dataset_id, spec.rules.category_id)
        ]
        view = service.view(query)
        (review,) = view.page.rows
        self.assertEqual(review.values["command"], "docker compose ps")
        service.decide(
            DecisionRequest(
                dataset_id=spec.dataset_id,
                snapshot_id=view.batch.snapshot.snapshot_id,
                change=DecisionChange(
                    batch_id=view.batch.batch_id,
                    generation=view.batch.generation,
                    expected_row_revision=0,
                    candidate_id=review.review_record_id,
                    decision="approve",
                    reviewer="fixture reviewer",
                    edits={"risk_id": second.id},
                ),
            )
        )
        batch = service.view(query).batch
        with self.assertRaises(HumanReviewError) as pending:
            service.complete(
                CompletionRequest(
                    dataset_id=spec.dataset_id,
                    snapshot_id=batch.snapshot.snapshot_id,
                    expected=batch,
                    reviewer="fixture reviewer",
                )
            )
        self.assertEqual(pending.exception.code, "pending")
        attest_fixture_release(home, instance, spec.dataset_id)
        batch = service.view(query).batch
        release = service.continue_review(
            CompletionRequest(
                dataset_id=spec.dataset_id,
                snapshot_id=batch.snapshot.snapshot_id,
                expected=batch,
                reviewer="fixture reviewer",
            )
        )
        assert release.publication is not None
        payload = service.download(
            PublicationTarget(
                dataset_id=spec.dataset_id,
                publication_id=release.publication.publication_id,
            )
        )
        self.assertEqual(
            {
                (r["command"], r["risk"], r["human_reviewed"])
                for r in csv.DictReader(io.StringIO(payload.decode()))
            },
            {
                ("kubectl get pods", second.canonical, "false"),
                ("docker compose ps", second.canonical, "true"),
            },
        )
