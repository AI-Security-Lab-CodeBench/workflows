import csv
import io
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dagster import AssetKey
from guarded_labeling_fixture import LIVE_QUOTES, LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pydantic import JsonValue, TypeAdapter
from starlette.testclient import TestClient
from test_batch_labeling import tool_reply
from test_dataset_rules import make_rules
from test_labeling_tables import unsupported_plan_reply

from codebench_pipeline.artifact_views import ArtifactKey, ArtifactQuery, ArtifactTable
from codebench_pipeline.batch_labeling_protocol import SubmittedLabel
from codebench_pipeline.data_api import make_dataset_api
from codebench_pipeline.data_view_models import DatasetQueryRequest, TableResponse
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.git_publication_config import DatasetPublicationSettings
from codebench_pipeline.guarded_publication_controls import record_control
from codebench_pipeline.human_review import HumanReviewError
from codebench_pipeline.inference_capacity import CapacityConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.review_api_models import PublicationTarget
from codebench_pipeline.review_service import ReviewService
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.scoring_tree import EnabledTree
from codebench_pipeline.storage import IntegrityError


def fixture_reply(name: str, arguments: dict[str, JsonValue], *, all_uncertain: bool) -> HTTPResponse:
    if name != "finalize":
        return tool_reply(name, arguments)
    submission = SubmittedLabel.model_validate(arguments)
    row = submission.outcome
    label = row.label
    assert label is not None
    if label.util == "terraform":
        return unsupported_plan_reply(name, arguments)
    if label.util == "kubectl":
        label = label.model_copy(
            update={"risk_id": "CAT-3.2", **({"severity_confidence": "low"} if all_uncertain else {})}
        )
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
        self.check_release(all_uncertain=False)

    def test_only_uncertain_labels_publish_an_empty_release(self) -> None:
        self.check_release(all_uncertain=True)

    def check_release(self, *, all_uncertain: bool) -> None:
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
        cycle = NativeDatasetCycle(home)
        graph = cycle.definitions.resolve_asset_graph()
        audit_key = AssetKey(["datasets", "uncertain_candidates"])
        release_key = AssetKey(["datasets", "dataset_release"])
        self.assertEqual(graph.get(audit_key).group_name, "test_dataset_crawl/audit")
        self.assertNotIn(audit_key, graph.get_ancestor_asset_keys(release_key))
        for stage in ("human_review_queue", "map_human_review_queue_config", "human_review_decisions"):
            self.assertNotIn(AssetKey(["datasets", stage]), graph.get_all_asset_keys())
        with patch(
            "guarded_labeling_fixture.tool_reply",
            side_effect=partial(fixture_reply, all_uncertain=all_uncertain),
        ):
            cycle.drain(instance, partition=spec.rules.category_id)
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
        audit = data.query("uncertain_candidates", query)
        release = data.query("dataset_release", query)
        assert isinstance(audit, TableResponse) and isinstance(release, TableResponse)
        expected_audit = {"docker compose ps", "kubectl get pods"} if all_uncertain else {"docker compose ps"}
        self.assertEqual({row.values["command"] for row in audit.page.rows}, expected_audit)
        self.assertEqual(release.publication_state, "published")
        self.assertEqual(
            [(r.values["command"], r.values["risk"], r.values["human_reviewed"]) for r in release.page.rows],
            [] if all_uncertain else [("kubectl get pods", second.canonical, "false")],
        )
        policy_root = home / "synthetic-publication"
        policy_root.mkdir()
        (policy_root / "dataset.json").write_text(DatasetPublicationSettings(
            repository="git@github.com:fixture/example.git",
            risk_branches={risk.id: f"feat/data_{risk.id}" for risk in rules.risks},
            min_coverage_per_risk_percent=90,
        ).model_dump_json())
        with (
            patch("codebench_pipeline.git_publication_assets.PUBLICATION_CONFIG", policy_root),
            self.assertRaisesRegex(IntegrityError, "at least 90%"),
        ):
            cycle.definitions.resolve_job_def("publish_category").execute_in_process(
                instance=instance, partition_key=spec.rules.category_id,
            )
        for asset_key, expected_rows in (
            (audit_key, len(expected_audit)),
            (release_key, int(not all_uncertain)),
        ):
            key = ArtifactKey(asset_key=tuple(asset_key.path))
            self.assertEqual(data.artifacts.partitions(key).partitions, (spec.rules.category_id,))
            table = data.artifacts.query(
                ArtifactQuery(asset_key=key.asset_key, partition_key=spec.rules.category_id)
            )
            self.assertIsInstance(table, ArtifactTable)
            assert isinstance(table, ArtifactTable)
            self.assertEqual(table.page.total_rows, expected_rows)
        event = instance.get_latest_materialization_event(release_key)
        assert event is not None
        review = ReviewService(home, data)
        self.assertEqual(review.partitions(), ())
        contents = review.download(
            PublicationTarget(dataset_id=spec.dataset_id, publication_id=f"certain-{event.run_id}")
        )
        records = list(csv.DictReader(io.StringIO(contents.decode())))
        self.assertEqual([row["command"] for row in records], [] if all_uncertain else ["kubectl get pods"])
        for job in ("audit_bashguard_syntax", "summarize_dataset_release"):
            result = cycle.definitions.resolve_job_def(job).execute_in_process(
                instance=instance, partition_key=spec.rules.category_id,
            )
            self.assertTrue(result.success)
        stats_key = ArtifactKey(asset_key=("datasets", "release_stats"))
        self.assertEqual(graph.get(AssetKey(stats_key.asset_key)).group_name, "test_dataset_crawl/stats")
        self.assertEqual(data.artifacts.partitions(stats_key).partitions, (spec.rules.category_id,))
        stats = data.artifacts.query(ArtifactQuery(asset_key=stats_key.asset_key, partition_key=spec.rules.category_id))
        assert isinstance(stats, ArtifactTable)
        self.assertNotEqual(stats.publication_state, "stale")
        rows = [r.values for r in stats.page.rows]
        self.assertEqual({r["label"]: r["count"] for r in rows if r["series"] == "risk"}, {
            rules.risks[0].canonical: 0, second.canonical: int(not all_uncertain),
        })
        self.assertEqual({(r["subrisk"], r["label"]): r["count"] for r in rows if r["series"] == "action"}, {
            (risk.canonical, action.name): int(not all_uncertain and risk == second and action.name == "allow")
            for risk in rules.risks for action in rules.classes
        })
        self.assertEqual(sum(r["count"] for r in rows if r["series"] == "uncertainty"), len(expected_audit))
        self.assertEqual(sum(r["count"] for r in rows if r["series"] == "failures"), 1)
        self.assertEqual(sum(r["count"] for r in rows if r["series"] == "syntax"), 4)
        syntax_key = ArtifactKey(asset_key=("datasets", "bashguard_syntax_audit"))
        self.assertEqual(data.artifacts.partitions(syntax_key).partitions, (spec.rules.category_id,))
        syntax = data.artifacts.query(ArtifactQuery(asset_key=syntax_key.asset_key, partition_key=spec.rules.category_id))
        assert isinstance(syntax, ArtifactTable)
        self.assertNotEqual(syntax.publication_state, "stale")
        self.assertEqual(syntax.page.total_rows, 4)
        url = rows[0]["report_url"].removeprefix("/codebench/api")
        with TestClient(make_dataset_api(data, None, 3000), base_url="http://localhost:3000") as client:
            page = client.get(url)
            self.assertEqual(page.status_code, 200)
            self.assertIn("sandbox allow-scripts", page.headers["content-security-policy"])
            for anchor in ("category", "risk", "action", "syntax", "uncertainty", "failures"):
                self.assertIn(f'href="#{anchor}"', page.text)
                self.assertIn(f'id="{anchor}"', page.text)
            self.assertNotIn("kubectl get pods", page.text)
            self.assertEqual(client.get(url[:-69] + "0" * 64 + ".html").status_code, 404)
        if not all_uncertain:
            with review.store.transaction(dataset_id=spec.dataset_id) as tx:
                record_control(tx, spec.dataset_id, "hold", actor=0)
            self.assertEqual(data.read_current(spec.dataset_id, "dataset_release").publication_state, "stale")
            with self.assertRaises(HumanReviewError):
                review.download(
                    PublicationTarget(dataset_id=spec.dataset_id, publication_id=f"certain-{event.run_id}")
                )
