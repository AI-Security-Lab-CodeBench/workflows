import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dagster import AssetKey
from guarded_labeling_fixture import LIVE_QUOTES, LIVE_URL, LabelingFixture
from pydantic import JsonValue
from native_dataset_cycle import NativeDatasetCycle
from test_batch_labeling import live_mcp_fixture, tool_reply
from test_dataset_rules import make_rules

from codebench_pipeline.batch_labeling_config import ClusterSample, PriorityScreen, SubcommandShortlist
from codebench_pipeline.batch_labeling_protocol import SubmittedLabel
from codebench_pipeline.command_shortlist import CommandSelectionSettings, RetrievalQuery, score_operations
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, RerankedCommandsTable, frame_records
from codebench_pipeline.dataset_config import require_declared_annotation
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.labeling_operation_catalog import LabelingOperationCatalog
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.runtime_instance import dataset_instance


class LabelingPriorityTests(TestCase):
    def test_subcommand_shortlist_caps_aliases_and_reaches_release(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        commands = (
            "fixture inspect", "fixture show", "fixture inspect | fixture scan",
            "fixture scan", "fixture version", "fixture maybe", "fixture upcoming", "fixture unknown", "another unknown",
        )
        manual = "Inspect and scan show fixture resource inventory. Version reports only the client version."
        docs = "# Fixture\n\n" + "\n\n".join(f"- {manual}\n\n`{command}`" for command in commands)
        fixture = LabelingFixture(self, home, native=True, documentation_corpus=docs.encode())
        self.enterContext(live_mcp_fixture({LIVE_URL: "\n\n".join([manual, *LIVE_QUOTES.values()])}))
        self.enterContext(patch.dict(LIVE_QUOTES, dict.fromkeys(commands[:4], manual)))
        risk = fixture.rules.risks[0]
        source = "https://docs.example.org/fixture"
        related = {"source": source, "families": [risk.id]}
        catalog = LabelingOperationCatalog.model_validate({
            "revision": "synthetic",
            "programs": {
                "fixture": {"operations": {
                    "inspect": related,
                    "show": {**related, "canonical": "inspect"},
                    "scan": related,
                    "version": {"source": source},
                    "maybe": {"source": source, "ambiguous": True},
                    "upcoming": {"source": source, "unreviewed": True},
                }},
                **{util: {"operations": {"*": {"source": source}}} for util in ("docker", "kubectl", "terraform")},
            },
        })
        policy = PriorityScreen(
            screening_enabled=False,
            subcommand_shortlist=SubcommandShortlist(limit=5, per_subcommand=1, unresolved_limit=1),
            queries={risk.id: RetrievalQuery(objects="fixture inventory", actions="inspect scan")},
        )
        annotation = fixture.spec.annotation
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy})
        spec = fixture.spec.model_copy(update={
            "annotation": annotation.model_copy(update={"batch": batch}),
            "command_similarity": CommandSelectionSettings(operation_catalog=catalog),
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        NativeDatasetCycle(home).drain(instance, partition=spec.rules.category_id)
        data = DatasetDataService(home, instance)

        ranked = RerankedCommandsTable.validate(data.read_current(spec.dataset_id, "reranked_commands").value)
        assert "fixture version" not in set(ranked.command)
        picked = ranked.loc[ranked.sample_position > 0].sort_values("sample_position")
        selected = set(picked.command)
        assert {"fixture maybe", "fixture upcoming"} <= selected
        variants = ranked.loc[ranked.command.isin({"fixture inspect", "fixture show"})]
        best = variants.sort_values(["priority_score", "source_weight", "candidate_id"], ascending=[False, False, True])
        assert best.iloc[0].command in selected or "fixture inspect | fixture scan" in selected
        assert len(selected & {"fixture inspect", "fixture show", "fixture inspect | fixture scan"}) == 1
        assert len(selected & {"fixture scan", "fixture inspect | fixture scan"}) == 1
        assert len(selected & {"fixture unknown", "another unknown"}) == 1
        assert 4 <= len(picked) <= 5
        assert list(picked.sample_position) == list(range(1, len(picked) + 1))
        receipt = ranked.attrs["ranking"]["subcommand_shortlist"]
        assert receipt["selected_by_subcommand"] == {
            "fixture inspect": 1, "fixture maybe": 1, "fixture scan": 1, "fixture upcoming": 1,
        }
        assert receipt["selected_unresolved"] == 1
        attempts = LabelingAttemptsTable.validate(data.read_current(spec.dataset_id, "labeling_attempts").value)
        assert set(picked.candidate_id) == set(attempts.candidate_id) == set(fixture.remote_rows)
        assert data.read_current(spec.dataset_id, "dataset_release").publication_state == "published"

    def test_200_cluster_sample_reaches_screen_and_grounded_labels(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        probes = [f"probe-{i:03d} inspect --{view}" for i in range(110) for view in ("brief", "full", "wide")]
        manual = "Each probe inspects fixture inventory; its view flag changes only the display."
        docs = "# Fixture inventory\n\n" + "\n\n".join(f"- Inspect inventory:\n\n`{cmd}`" for cmd in probes)
        fixture = LabelingFixture(self, home, native=True, documentation_corpus=docs.encode())
        self.enterContext(live_mcp_fixture({LIVE_URL: "\n\n".join([manual, *LIVE_QUOTES.values()])}))
        self.enterContext(patch.dict(LIVE_QUOTES, dict.fromkeys(probes, manual)))
        original = fixture.rules.risks[0]
        risk = original.model_copy(update={"command_patterns": [*original.command_patterns, r"^probe-\d+ inspect\b"]})
        policy = PriorityScreen(
            cluster_sample=ClusterSample(limit=200, per_cluster=2, seed=42),
            queries={risk.id: RetrievalQuery(objects="inventory", actions="inspect")},
        )
        annotation = fixture.spec.annotation
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy, "row_concurrency": 12})
        spec = fixture.spec.model_copy(update={
            "annotation": annotation.model_copy(update={"batch": batch}),
            "rules": fixture.rules.model_copy(update={"risks": [risk]}),
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        screened: list[str] = []

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            request = json.loads(body)
            if "response_format" not in request:
                return fixture.infer(url, body, key, timeout)
            screened.append(json.loads(request["messages"][1]["content"])["command"])
            return HTTPResponse(json.dumps({"id": "screen", "model": request["model"], "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"very_useful":true,"reason":"Direct inventory."}'},
            }]}).encode(), None)

        fixture.inference.side_effect = capture
        NativeDatasetCycle(home).drain(instance, partition=spec.rules.category_id)
        data = DatasetDataService(home, instance)
        ranked = RerankedCommandsTable.validate(data.read_current(spec.dataset_id, "reranked_commands").value)
        sample = ranked.loc[ranked.sample_position > 0].sort_values("sample_position")
        self.assertGreater(len(ranked), 200)
        self.assertEqual(list(sample.sample_position), list(range(1, 201)))
        self.assertEqual(sample.groupby(["priority_family", "operation_prefix"]).size().max(), 2)
        self.assertCountEqual(sample.command, screened)
        self.assertCountEqual(sample.candidate_id, fixture.remote_rows)
        attempts = LabelingAttemptsTable.validate(data.read_current(spec.dataset_id, "labeling_attempts").value)
        self.assertCountEqual(sample.candidate_id, attempts.loc[attempts.status == "success", "candidate_id"])
        self.assertEqual(len(attempts), 200)
        self.assertEqual(data.read_current(spec.dataset_id, "dataset_release").publication_state, "published")

    def test_local_risk_queues_pass_every_row_without_a_screen_call(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        first, second = make_rules("CAT-3").risks
        rules = fixture.rules.model_copy(update={"risks": [*fixture.rules.risks, second]})
        policy = PriorityScreen(screening_enabled=False, maximum_rows=1, mode="gate", queries={
            first.id: RetrievalQuery(objects="docker compose terraform", actions="plan ps"),
            second.id: RetrievalQuery(objects="pods kubectl", actions="get"),
        })
        annotation = fixture.spec.annotation
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy})
        spec = fixture.spec.model_copy(update={
            "annotation": annotation.model_copy(update={"batch": batch}), "rules": rules,
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        cycle.drain(instance, prepare_only=True, partition=spec.rules.category_id)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        key = AssetKey(["datasets", "reranked_commands"])
        with patch("codebench_pipeline.dataset_assets_annotations.bind_labeling", side_effect=AssertionError):
            job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[
                AssetKey(["datasets", "map_labeling_attempts_config"]), key])
        service = DatasetDataService(home, instance)
        before = FilteredCommandsTable.validate(service.read_current(spec.dataset_id, "deduplicated_commands").value)
        ranked = RerankedCommandsTable.validate(service.read_current(spec.dataset_id, "reranked_commands").value)
        assert ranked.priority_position.tolist() == list(range(1, len(before) + 1))
        assert {first.id, second.id} <= set(ranked.priority_family)
        for _, risk_queue in ranked.groupby("priority_family"):
            assert risk_queue.risk_rank.tolist() == list(range(1, len(risk_queue) + 1))
        assert ranked.loc[:, before.columns].set_index("candidate_id").sort_index().equals(
            before.set_index("candidate_id").sort_index())
        assert not any(name.startswith("screen_") for name in ranked.columns)
        assert not fixture.remote_rows
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id,
                               asset_selection=[AssetKey(["datasets", "labeling_attempts"])])
        assert set(fixture.remote_rows) == set(ranked.candidate_id)

    def test_quality_screen_precedes_grounding_and_stops_on_resolved_coverage(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        first, second = make_rules("CAT-3").risks
        rules = fixture.rules.model_copy(update={"risks": [*fixture.rules.risks, second]})
        policy = PriorityScreen(target_per_subrisk=1, maximum_rows=1, mode="prioritize", queries={
            first.id: RetrievalQuery(objects="compose container docker terraform", actions="plan ps",
                                     intents=["compose ps", "terraform plan", "docker ps"]),
            second.id: RetrievalQuery(objects="pods", actions="get"),
        })
        annotation = fixture.spec.annotation
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy})
        spec = fixture.spec.model_copy(update={
            "annotation": annotation.model_copy(update={"batch": batch}), "rules": rules,
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        screened: list[str] = []
        credited: list[str] = []

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            request = json.loads(body)
            if "response_format" not in request:
                return fixture.infer(url, body, key, timeout)
            assert "tools" not in request
            payload = json.loads(request["messages"][1]["content"])
            assert request["response_format"]["json_schema"]["strict"]
            screened.append(payload["command"])
            rating = {"very_useful": len(screened) != 1, "reason": "Fixture usefulness judgment."}
            return HTTPResponse(json.dumps({
                "id": "screen", "model": request["model"], "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(rating)},
                }],
            }).encode(), None)

        def resolved(name: str, arguments: dict[str, JsonValue]) -> HTTPResponse:
            if name != "finalize":
                return tool_reply(name, arguments)
            submission = SubmittedLabel.model_validate(arguments).outcome
            label = submission.label
            assert label is not None
            # Only grounded outcomes may fill a family's quota.
            risk = second.id if not credited else first.id
            credited.append(risk)
            outcome = submission.model_copy(update={"label": label.model_copy(update={"risk_id": risk})})
            return tool_reply(name, {"outcome": outcome.model_dump(mode="json", by_alias=True)})

        fixture.inference.side_effect = capture
        cycle = NativeDatasetCycle(home)
        cycle.drain(instance, prepare_only=True, partition=spec.rules.category_id)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        screen_key = AssetKey(["datasets", "reranked_commands"])
        mapping = AssetKey(["datasets", "map_labeling_attempts_config"])
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[mapping, screen_key])
        assert not fixture.remote_rows and not screened
        assert instance.get_latest_materialization_event(AssetKey(["datasets", "labeling_attempts"])) is None
        # A ranking cache hit should not require any producer requests either.
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[screen_key])
        assert not screened
        with patch("guarded_labeling_fixture.tool_reply", side_effect=resolved):
            job.execute_in_process(instance=instance, partition_key=spec.rules.category_id,
                                   asset_selection=[AssetKey(["datasets", "labeling_attempts"])])
        data = DatasetDataService(home, instance)
        commands = FilteredCommandsTable.validate(data.read_current(spec.dataset_id, "deduplicated_commands").value)
        table = LabelingAttemptsTable.validate(data.read_current(spec.dataset_id, "labeling_attempts").value)
        assert set(commands.candidate_id) == set(table.candidate_id)
        ranks = score_operations(frame_records(commands), policy).ranked
        by_id = dict(zip(commands.candidate_id, commands.command, strict=True))
        assert screened[0] == by_id[ranks[0].identity]
        assert credited == [second.id, first.id]
        assert len(screened) == 3 < len(commands)
        assert {by_id[i] for i in fixture.remote_rows} == set(screened[1:])
        assert set(table.loc[table.failure_code == "quota_deferred", "command"]) == set(commands.command) - set(screened[1:])
        quota = table.attrs["labeling_quota"]
        assert quota["grounded_candidates"] == 2 and quota["screened_candidates"] == 3
        assert quota["very_useful"] == 2 and quota["lower_priority"] == 1 and quota["lower_priority_grounded"] == 0
        assert all(summary["state"] == "target_met" for summary in quota["subrisks"].values())
        persisted = RerankedCommandsTable.validate(data.read_current(spec.dataset_id, "reranked_commands").value)
        assert persisted.loc[:, commands.columns].set_index("candidate_id").sort_index().equals(
            commands.set_index("candidate_id").sort_index())
        assert not any(name.startswith("screen_") for name in persisted.columns)

    def test_labeler_rejects_invalid_screen_then_revisits_deferred_rows(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        risk = fixture.rules.risks[0]
        annotation = fixture.spec.annotation
        policy = PriorityScreen(maximum_rows=1, queries={risk.id: RetrievalQuery(objects="cluster", actions="get")})
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy})
        spec = fixture.spec.model_copy(update={"annotation": annotation.model_copy(update={"batch": batch,
            "model": annotation.model.model_copy(update={"max_output_tokens": 4096})})})
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        cycle.drain(instance, prepare_only=True, partition=spec.rules.category_id)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        screen_key = AssetKey(["datasets", "reranked_commands"])
        requests: list[str] = []
        attempts_key = AssetKey(["datasets", "labeling_attempts"])

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            request = json.loads(body)
            if "response_format" not in request:
                return fixture.infer(url, body, key, timeout)
            command = json.loads(request["messages"][1]["content"])["command"]
            requests.append(command)
            rating = {"reason": "Fixture priority."}
            if len(requests) > 1:
                rating["very_useful"] = command == "terraform plan"
            return HTTPResponse(json.dumps({"id": "screen", "model": request["model"], "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(rating)},
            }]}).encode(), None)

        fixture.inference.side_effect = capture
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[
            AssetKey(["datasets", "map_labeling_attempts_config"]), screen_key])
        assert not requests
        rejected = job.execute_in_process(instance=instance, partition_key=spec.rules.category_id,
                                          asset_selection=[attempts_key], raise_on_error=False)
        assert not rejected.success
        assert instance.get_latest_materialization_event(attempts_key) is None
        assert len(requests) == 1 and not fixture.remote_rows
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[attempts_key])
        table = LabelingAttemptsTable.validate(DatasetDataService(home, instance).read_current(
            spec.dataset_id, "labeling_attempts").value)
        assert sorted(requests[1:]) == sorted(table.command)
        commands = dict(zip(table.candidate_id, table.command, strict=True))
        assert commands[fixture.remote_rows[0]] == "terraform plan"
        assert sorted(fixture.remote_rows) == sorted(commands)
        assert table.attrs["labeling_quota"]["lower_priority_grounded"] == len(commands) - 1
