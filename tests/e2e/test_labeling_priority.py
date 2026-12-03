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
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, ScreenedCommandsTable, frame_records
from codebench_pipeline.dataset_config import require_declared_annotation
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.runtime_instance import dataset_instance


class LabelingPriorityTests(TestCase):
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
            screened.append(payload["command"])
            rating = {"quality": "weak" if len(screened) == 1 else "contrast", "family": first.id,
                      "operation": "fixture inventory", "reason": "Fixture usefulness judgment."}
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
            # First actual credit contradicts the screen. The next packet must
            # still seek a first-family row, and cannot stop on screen votes.
            risk = second.id if not credited else first.id
            credited.append(risk)
            outcome = submission.model_copy(update={"label": label.model_copy(update={"risk_id": risk})})
            return tool_reply(name, {"outcome": outcome.model_dump(mode="json", by_alias=True)})

        fixture.inference.side_effect = capture
        cycle = NativeDatasetCycle(home)
        cycle.drain(instance, prepare_only=True, partition=spec.dataset_id)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        screen_key = AssetKey(["datasets", "screened_commands"])
        mapping = AssetKey(["datasets", "map_labeling_attempts_config"])
        job.execute_in_process(instance=instance, partition_key=spec.dataset_id, asset_selection=[mapping, screen_key])
        assert not fixture.remote_rows and len(screened) == 3
        assert instance.get_latest_materialization_event(AssetKey(["datasets", "labeling_attempts"])) is None
        # A screen cache hit should not require any producer requests.
        job.execute_in_process(instance=instance, partition_key=spec.dataset_id, asset_selection=[screen_key])
        assert len(screened) == 3
        with patch("guarded_labeling_fixture.tool_reply", side_effect=resolved):
            job.execute_in_process(instance=instance, partition_key=spec.dataset_id,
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
        persisted = ScreenedCommandsTable.validate(data.read_current(spec.dataset_id, "screened_commands").value)
        assert persisted.loc[:, commands.columns].equals(commands)
        assert list(persisted.query("screen_position > 0").sort_values("screen_position").command) == screened
        assert persisted.attrs["quality_screen"]["pending"] == len(commands) - 3
