import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dagster import AssetKey
from guarded_labeling_fixture import LabelingFixture
from pydantic import JsonValue
from native_dataset_cycle import NativeDatasetCycle
from test_batch_labeling import tool_reply
from test_dataset_rules import make_rules

from codebench_pipeline.batch_labeling_config import PriorityScreen
from codebench_pipeline.batch_labeling_protocol import SubmittedLabel
from codebench_pipeline.command_shortlist import RetrievalQuery, score_operations
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, RerankedCommandsTable, frame_records
from codebench_pipeline.dataset_config import require_declared_annotation
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.runtime_instance import dataset_instance


class LabelingPriorityTests(TestCase):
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
        assert set(ranked.screen_quality) == {"disabled"} and not ranked.screen_position.any()
        assert not fixture.remote_rows
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id,
                               asset_selection=[AssetKey(["datasets", "labeling_attempts"])])
        assert set(fixture.remote_rows) == set(ranked.candidate_id)

    def test_quality_screen_precedes_grounding_and_stops_on_resolved_coverage(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        first, second = make_rules("CAT-3").risks
        rules = fixture.rules.model_copy(update={"risks": [*fixture.rules.risks, second]})
        policy = PriorityScreen(target_per_subrisk=1, maximum_rows=3, mode="prioritize", queries={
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
            ratings = {}
            for slot, row in payload["rows"].items():
                screened.append(row["command"])
                ratings[slot] = {"quality": "weak" if len(screened) == 1 else "contrast", "family": first.id,
                                 "operation": "fixture inventory", "reason": "Fixture usefulness judgment."}
            return HTTPResponse(json.dumps({
                "id": "screen", "model": request["model"], "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(ratings)},
                }],
            }).encode(), None)

        def resolved(name: str, arguments: dict[str, JsonValue]) -> HTTPResponse:
            if name != "finalize":
                return tool_reply(name, arguments)
            submission = SubmittedLabel.model_validate(arguments).outcome
            label = submission.label
            assert label is not None
            # First actual credit contradicts the screen. The next packet must
            # still seek a first-family row, and cannot stop on screen votes.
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
        assert not fixture.remote_rows and len(screened) == 3
        assert instance.get_latest_materialization_event(AssetKey(["datasets", "labeling_attempts"])) is None
        # A screen cache hit should not require any producer requests.
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[screen_key])
        assert len(screened) == 3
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
        assert set(table.loc[table.failure_code == "quota_deferred", "command"]) == {screened[0]}
        assert set(table.loc[table.failure_code == "screen_pending", "command"]) == set(commands.command) - set(screened)
        quota = table.attrs["labeling_quota"]
        assert quota["grounded_candidates"] == 2 and quota["screened_candidates"] == 3
        assert quota["quality_counts"] == {"weak": 1, "contrast": 2}
        assert all(summary["state"] == "target_met" for summary in quota["subrisks"].values())
        persisted = RerankedCommandsTable.validate(data.read_current(spec.dataset_id, "reranked_commands").value)
        assert persisted.loc[:, commands.columns].set_index("candidate_id").sort_index().equals(
            commands.set_index("candidate_id").sort_index())
        assert list(persisted.query("screen_position > 0").sort_values("screen_position").command) == screened
        assert persisted.attrs["quality_screen"]["pending"] == len(commands) - 3

    def test_multirow_screen_joins_by_key_and_rejects_missing_answer(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        risk = fixture.rules.risks[0]
        annotation = fixture.spec.annotation
        policy = PriorityScreen(maximum_rows=3, queries={risk.id: RetrievalQuery(objects="cluster", actions="get")})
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
        requests: list[int] = []

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            request = json.loads(body)
            rows = json.loads(request["messages"][1]["content"])["rows"]
            requests.append(len(rows))
            ratings = {slot: {"quality": "contrast", "family": risk.id, "operation": row["command"],
                              "reason": "Fixture contrast."} for slot, row in reversed(rows.items())}
            if len(requests) == 1:
                ratings.pop("r0")
            return HTTPResponse(json.dumps({"id": "screen", "model": request["model"], "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(ratings)},
            }]}).encode(), None)

        fixture.inference.side_effect = capture
        rejected = job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[
            AssetKey(["datasets", "map_labeling_attempts_config"]), screen_key], raise_on_error=False)
        assert not rejected.success
        assert instance.get_latest_materialization_event(screen_key) is None
        job.execute_in_process(instance=instance, partition_key=spec.rules.category_id, asset_selection=[screen_key])
        result = DatasetDataService(home, instance).read_current(spec.dataset_id, "reranked_commands").value
        rows = RerankedCommandsTable.validate(result).query("screen_position > 0")
        assert requests == [3, 3] and len(rows) == 3 and rows.command.equals(rows.screen_operation)
        assert instance.get_latest_materialization_event(AssetKey(["datasets", "labeling_attempts"])) is None
