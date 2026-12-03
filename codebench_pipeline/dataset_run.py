from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from codebench_pipeline.dataset_branches import COLLECTION_BRANCHES, FINALIZATION_STAGES, Branch, stage_branch
from codebench_pipeline.dataset_dependencies import DECLARED_INPUT_STAGES
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.definitions import build_definitions, dataset_run_config
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.storage import exclusive
from codebench_pipeline.train_assets import register_dataset_partitions

BuildStatus = Literal[
    "prepared",
    "waiting_for_sources",
    "awaiting_human_review",
    "reviewed",
    "review_completed",
    "unchanged",
    "published",
]
ReviewStage = Literal["annotations"]


class BranchOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    materialized_stages: tuple[str, ...]
    skipped_stages: tuple[str, ...]
    blocked_stages: tuple[str, ...]
    status: BuildStatus
    review_stage: ReviewStage | None = None
    review_batch_id: str | None = None
    review_snapshot_id: str | None = None


class BuildOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    run_id: str | None
    release_run_id: str | None = None
    publication_waiting_reason: str | None = None
    job: str = "build_dataset"
    dataset: str
    category: str
    storage: str
    materialized_stages: tuple[str, ...]
    skipped_stages: tuple[str, ...]
    blocked_stages: tuple[str, ...]
    selection_reasons: dict[str, str]
    cache_hits: dict[str, bool]
    status: BuildStatus
    review_stage: ReviewStage | None
    review_batch_id: str | None
    review_snapshot_id: str | None
    branches: dict[Branch, BranchOutcome]


def refresh_registered_configuration(dataset_id: str, home: Path) -> str:
    registry = DatasetRegistry(home)
    spec = registry.get(dataset_id)
    registry.bind_category(spec)
    with dataset_instance(home) as instance:
        register_dataset_partitions(instance, spec)
        result = (
            build_definitions(home)
            .resolve_job_def("refresh_dataset_configuration")
            .execute_in_process(
                instance=instance,
                partition_key=spec.rules.category_id,
            )
        )
        return result.run_id


def run_registered(dataset_id: str, home: Path, *, prepare_only: bool = False) -> BuildOutcome:
    """Force the named native job for one registered partition."""
    registry = DatasetRegistry(home)
    spec = registry.get(dataset_id)
    registry.bind_category(spec)
    job_name = "prepare_dataset" if prepare_only else "build_dataset"
    with exclusive(home / "build-locks" / f"{spec.dataset_id}.lock"), dataset_instance(home) as instance:
        register_dataset_partitions(instance, spec)
        result = (
            build_definitions(home)
            .resolve_job_def(job_name)
            .execute_in_process(
                instance=instance,
                partition_key=spec.rules.category_id,
                run_config=dataset_run_config(spec),
            )
        )
        caches: dict[str, bool] = {}
        for event in result.get_asset_materialization_events():
            materialization = event.step_materialization_data.materialization
            stage = "/".join(materialization.asset_key.path[1:])
            if stage in DECLARED_INPUT_STAGES:
                caches[stage] = materialization.metadata["cache_hit"].value is True
        status: BuildStatus = "prepared" if prepare_only else "published"
        branches: dict[Branch, BranchOutcome] = {}
        for descriptor in COLLECTION_BRANCHES:
            branch = descriptor.namespace
            materialized = tuple(
                stage for stage in caches if stage not in FINALIZATION_STAGES and stage_branch(stage) == branch
            )
            branches[branch] = BranchOutcome(
                materialized_stages=materialized, skipped_stages=(), blocked_stages=(), status=status,
            )
        outcome = BuildOutcome(
            run_id=result.run_id,
            release_run_id=result.run_id if "dataset_release" in caches else None,
            publication_waiting_reason=None,
            job=job_name,
            dataset=dataset_id,
            category=spec.rules.category_id,
            storage=spec.storage.backend,
            materialized_stages=tuple(caches),
            skipped_stages=(),
            blocked_stages=(),
            selection_reasons={},
            cache_hits=caches,
            status=status,
            review_stage=None,
            review_batch_id=None,
            review_snapshot_id=None,
            branches=branches,
        )
        (home / f"build-{result.run_id}.json").write_text(outcome.model_dump_json(indent=2), encoding="utf-8")
        return outcome
