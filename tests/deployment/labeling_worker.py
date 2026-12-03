"""Synthetic, offline half of the two-image test. Run inside the labeling image."""

import sys
from hashlib import sha256
from pathlib import Path
from threading import Lock
from unittest import TestCase
from unittest.mock import patch

import httpx2
from dagster import AssetKey, AssetRecordsFilter, DagsterRunStatus
from guarded_labeling_fixture import LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pandas import DataFrame

from codebench_pipeline.config_assets import GLOBAL_CONFIG
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import LabelingAttemptsTable
from codebench_pipeline.dataset_cli import configure_rules
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.definitions import DEFAULT_HOME
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.rules_registration_config import RulesPolicy
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.train_assets import register_dataset_partitions
from tests.e2e.test_rules_pipeline import _GUIDE, _RUNTIME, _split  # pyright: ignore[reportPrivateUsage]


def main(home: Path) -> None:
    case = TestCase()
    try:
        fixture = LabelingFixture(case, home, native=True)
        blobs: dict[str, bytes] = {}
        # The rules worker serves its own image's synthetic model/evaluator on loopback.
        origin = "http://127.0.0.1:14411"
        annotation = fixture.spec.annotation
        assert annotation.batch is not None
        spec = fixture.spec.model_copy(update={
            "train": _split(blobs, 0, {"zrok version": ("CAT-3", "ask"), "pwd": ("CAT-3", "allow")}),
            "annotation": annotation.model_copy(update={
                "model": annotation.model.model_copy(update={"temperature": 0.0, "base_url": f"{origin}/v1"}),
                "batch": annotation.batch.model_copy(update={
                    "inference_mode": "plain", "reasoning_effort": "none", "capacity": None,
                }),
            }),
        })
        DatasetRegistry(home).register(spec)
        with dataset_instance(home) as instance:
            register_dataset_partitions(instance, spec)
            policy = RulesPolicy.model_validate({
                "categories": ("CAT-3",), "runtime": {"base_url": origin, "version": _RUNTIME},
                "prompt_guide": {"path": "guide.json", "sha256": sha256(_GUIDE.read_bytes()).hexdigest()},
                "sample": {"count": 2},
            }).model_dump_json().encode()
            base_run = configure_rules(home, payload=policy, expected_sha256=sha256(policy).hexdigest(),
                                       runtime_version=None, guide_sha256=None)
            cycle = NativeDatasetCycle(home)
            assets = cycle.definitions.get_implicit_global_asset_job_def()
            assets.execute_in_process(instance=instance, partition_key="CAT-3",
                                      asset_selection=[AssetKey(["datasets", "category_rules"])])
            cycle.drain(instance, prepare_only=True, partition="CAT-3")
            repository = httpx2.Client(transport=httpx2.MockTransport(
                lambda req: httpx2.Response(200, stream=httpx2.ByteStream(blobs[req.url.path]))))
            with repository, patch("codebench_pipeline.repository_tree._repository_client", return_value=repository):
                cycle.definitions.resolve_job_def("load_train_category").execute_in_process(
                    instance=instance, partition_key="CAT-3")
            cycle.definitions.resolve_job_def("merge_train_data").execute_in_process(instance=instance)

            lock = Lock()
            resumed = False

            def infer(url: str, body: bytes, key: str | None, timeout: float) -> HTTPResponse:
                nonlocal resumed
                with lock:
                    if not resumed:
                        print("LABELING_IN_FLIGHT", flush=True)
                        assert sys.stdin.readline().strip() == "resume", "Peer rules worker failed"
                        resumed = True
                return fixture.infer(url, body, key, timeout)

            case.enterContext(patch("codebench_pipeline.batch_labeling.plain_complete", side_effect=infer))
            result = assets.execute_in_process(instance=instance, partition_key="CAT-3", asset_selection=[
                AssetKey(["datasets", key]) for key in
                ("map_labeling_attempts_config", "reranked_commands", "labeling_attempts")
            ])
            assert resumed and result.success and fixture.remote_rows
            data = DatasetDataService(home, instance)
            table = data.read_current(spec.dataset_id, "labeling_attempts").value
            assert isinstance(table, DataFrame)
            attempts = LabelingAttemptsTable.validate(table)
            assert set(attempts.status) == {"success"} and len(attempts) == 4
            captures = instance.fetch_materializations(AssetKey(["codebench", "patterns_capture"]), limit=2).records
            (capture,) = captures
            assert capture.asset_materialization is not None
            assert capture.asset_materialization.metadata["verified requirements"].value == 1
            stats = instance.get_run_stats(capture.run_id)
            run = instance.get_run_by_id(capture.run_id)
            assert run is not None and run.status == DagsterRunStatus.SUCCESS
            labeling_stats = instance.get_run_stats(result.run_id)
            assert labeling_stats.start_time is not None and labeling_stats.end_time is not None
            assert stats.start_time is not None and stats.end_time is not None
            assert labeling_stats.start_time < stats.start_time <= stats.end_time < labeling_stats.end_time
            bases = instance.fetch_materializations(AssetRecordsFilter(GLOBAL_CONFIG), limit=2).records
            assert [record.run_id for record in bases] == [base_run]
            for scope in ("rules_train_sample", "labeling_attempts"):
                mapping = instance.get_latest_materialization_event(AssetKey(["datasets", f"map_{scope}_config"]))
                assert mapping and mapping.asset_materialization and mapping.asset_materialization.tags
                assert mapping.asset_materialization.tags["dagster/input_event_pointer/datasets/global_config"] == str(
                    bases[0].storage_id)
            print(f"PASS base={base_run} materializations=1 labeling={result.run_id} "
                  f"labeled_rows={len(attempts)} rules_capture={capture.run_id} verified_requirements=1", flush=True)
    finally:
        case.doCleanups()


main(DEFAULT_HOME)
