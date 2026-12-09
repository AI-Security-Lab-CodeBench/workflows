from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Final

from dagster import (
    AssetKey,
    AssetRecordsFilter,
    DagsterInstance,
    Definitions,
    DynamicPartitionsDefinition,
    EventLogRecord,
    PartitionsDefinition,
)
from dagster._core.definitions.data_version import StaleStatus, extract_data_version_from_entry
from pydantic import BaseModel, ValidationError

from codebench_pipeline.artifact_currentness import ArtifactCurrentness
from codebench_pipeline.artifact_schemas import ArtifactOutput, artifact_outputs
from codebench_pipeline.artifact_storage_binding import record_binding, text_metadata
from codebench_pipeline.artifact_views import (
    ArtifactBinding,
    ArtifactKey,
    ArtifactPartitions,
    ArtifactQuery,
    ArtifactTarget,
    RunConfigBinding,
)
from codebench_pipeline.bashguard_audit_asset import AUDIT_IO_MANAGER
from codebench_pipeline.config_assets import (
    COLLECTION_SCOPES,
    CONFIG_DIRECTORY,
    PRIVATE_RULES_RUN_ARTIFACTS,
    ConfigRunIOManager,
    mapping_key,
)
from codebench_pipeline.data_view_models import DatasetViewError
from codebench_pipeline.dataset_branches import annotation_stage_id, asset_branch, automatic_stage_id
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.finalization_cache_reuse import materialization_attempt_succeeded
from codebench_pipeline.human_review_store import HumanReviewStore
from codebench_pipeline.rules_artifact_reader import (
    HIDDEN_RULES_OUTPUT_TYPES,
    LEGACY_RULES_OUTPUTS,
    PUBLIC_RULES_OUTPUT_TYPES,
    RETIRED_RULES_PARTITIONS,
)
from codebench_pipeline.rules_settings import RULES_CONFIG_IO
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.train_assets import TRAIN_TABLE_IO

_HISTORICAL_PARTITIONS: Final = DynamicPartitionsDefinition(name="dataset_builds")
_RETIRED_CONFIGS: Final = frozenset(
    tuple(mapping_key(scope).path) for scope in ("semantic_evidence", "labeling_documentation")
)
_LEGACY_RUN_CONFIGS: Final = _RETIRED_CONFIGS | frozenset(
    tuple(mapping_key(scope).path)
    for scope in (*COLLECTION_SCOPES.values(), "human_review_decisions", "labeling_failures")
)


class DatasetArtifactCatalog:
    """Bind dataset storage to the generic artifact viewer without resolving business inputs."""

    def __init__(self, home: Path, instance: DagsterInstance, definitions: Definitions | None = None) -> None:
        self.home = home
        self.instance = instance
        self.registry = DatasetRegistry(home)
        self.definitions = definitions

    @cached_property
    def outputs(self) -> dict[tuple[str, ...], ArtifactOutput]:
        from codebench_pipeline.definitions import build_definitions

        return artifact_outputs(self.definitions if self.definitions is not None else build_definitions(self.home))

    def _definition(self, key: tuple[str, ...]) -> ArtifactOutput:
        if (output := self.outputs.get(key)) is not None:
            return output
        if key in RETIRED_RULES_PARTITIONS:
            return ArtifactOutput(RULES_CONFIG_IO, "result", RETIRED_RULES_PARTITIONS[key], None)
        if key[0] == "datasets":
            manager = RULES_CONFIG_IO if key in _LEGACY_RUN_CONFIGS else ""
            return ArtifactOutput(manager, "result", _HISTORICAL_PARTITIONS, None)
        raise DatasetViewError("not_found", "No persisted artifact binding")

    @staticmethod
    def _access(key: tuple[str, ...], output: ArtifactOutput) -> tuple[bool, tuple[type[BaseModel], ...]]:
        model = output.model if output.model is not None and issubclass(output.model, BaseModel) else None
        legacy = LEGACY_RULES_OUTPUTS.get(key, ())
        private = key in PRIVATE_RULES_RUN_ARTIFACTS or model in PUBLIC_RULES_OUTPUT_TYPES
        if model in HIDDEN_RULES_OUTPUT_TYPES or (private and not legacy and model not in PUBLIC_RULES_OUTPUT_TYPES):
            raise DatasetViewError("not_found", "No public artifact binding")
        contracts = (model,) if model is not None and (not private or model in PUBLIC_RULES_OUTPUT_TYPES) else ()
        return private, (*contracts, *legacy)

    def partitions(self, key: ArtifactKey) -> ArtifactPartitions:
        try:
            output = self._definition(key.asset_key)
            self._access(key.asset_key, output)
        except DatasetViewError:
            return ArtifactPartitions(asset_key=key.asset_key, partitions=())
        partitions: list[str | None] = []
        candidates: Sequence[str | None]
        if output.partitions == _HISTORICAL_PARTITIONS:
            candidates = self.registry.keys()
        elif output.partitions is None:
            candidates = (None,)
        else:
            active = self._active_partitions(output.partitions)
            candidates = sorted(active & self.instance.get_materialized_partitions(AssetKey(key.asset_key)))
        for partition in candidates:
            try:
                self.resolve(ArtifactTarget(asset_key=key.asset_key, partition_key=partition))
            except DatasetViewError as error:
                if error.code not in {"not_found", "not_materialized"}:
                    raise
            else:
                partitions.append(partition)
        return ArtifactPartitions(asset_key=key.asset_key, partitions=tuple(partitions))

    def _active_partitions(self, partitions: PartitionsDefinition) -> set[str]:
        return set(partitions.get_partition_keys(dynamic_partitions_store=self.instance))

    def resolve(self, target: ArtifactTarget) -> ArtifactBinding | RunConfigBinding:
        output = self._definition(target.asset_key)
        private, contracts = self._access(target.asset_key, output)
        partition = target.partition_key
        if (partition is None) != (output.partitions is None) or (
            output.partitions is not None
            and output.partitions != _HISTORICAL_PARTITIONS
            and partition not in self._active_partitions(output.partitions)
        ):
            raise DatasetViewError("not_found", "No persisted artifact binding")
        records_filter = AssetRecordsFilter(
            asset_key=AssetKey(target.asset_key), asset_partitions=[partition] if partition is not None else None
        )
        records = self.instance.fetch_materializations(records_filter, limit=1).records
        if records and (
            records[0].asset_materialization is None or records[0].asset_materialization.partition != partition
        ):
            records = ()
        if output.manager_key == RULES_CONFIG_IO:
            directory = target.asset_key == tuple(CONFIG_DIRECTORY.path)
            observations: Sequence[EventLogRecord] = (
                self.instance.fetch_observations(records_filter, limit=1).records if directory else ()
            )
            record = max((*records, *observations), key=lambda item: item.storage_id, default=None)
            materialization = record.asset_materialization if record is not None else None
            if record is not None and (
                directory or (materialization is not None and materialization.partition == partition)
            ):
                digest = text_metadata(record, "codebench/config_digest")
                if private and (digest is None or not materialization_attempt_succeeded(
                    self.instance, record, output_name=output.name, retry_number="native",
                    manager_keys=frozenset({output.manager_key}),
                )):
                    raise DatasetViewError("not_materialized", "This rules asset has no persisted output")
                manager = ConfigRunIOManager(home=str(self.home))
                path = manager.run_output_path(record.run_id, records_filter.asset_key, partition)
                if path.is_file():
                    retired = target.asset_key in _RETIRED_CONFIGS
                    stale = retired
                    if directory and partition is not None:
                        try:
                            approved = self.registry.get_for_category(partition).config_directory
                            captured = manager.directory(record.run_id)
                            version = extract_data_version_from_entry(record.event_log_entry)
                            stale = (
                                approved is None
                                or version is None
                                or version.value != captured.digest
                                or captured.digest != approved.digest
                            )
                        except (FileNotFoundError, IntegrityError, ValidationError):
                            stale = True
                    return RunConfigBinding(
                        path, "stale" if stale else None, use_declared_schema=not retired,
                        digest=digest, private=private, contracts=contracts,
                    )
            raise DatasetViewError("not_materialized", "This config has no persisted output")
        if not records:
            raise DatasetViewError("not_materialized", "This artifact has no persisted materialization")
        latest = records[0]
        requested = target.snapshot_id if isinstance(target, ArtifactQuery) else None
        selected: list[EventLogRecord] = []
        if requested is None:
            selected.append(latest)
        else:
            cursor = None
            # Witness IDs pin the split digest and row index. Their original
            # split may predate the change from singleton to unpartitioned.
            historical_split = partition is None and target.asset_key in {
                ("train", "merged_rows"), ("test", "merged_rows")
            }
            while True:
                page = self.instance.fetch_materializations(records_filter, limit=100, cursor=cursor)
                selected.extend(
                    record
                    for record in page.records
                    if record.asset_materialization is not None
                    and (
                        record.asset_materialization.partition == partition
                        or (historical_split and record.asset_materialization.partition == CODEBENCH_DATASET_ID)
                    )
                    and text_metadata(record, "codebench/content_digest") == requested
                )
                if not page.has_more:
                    break
                cursor = page.cursor
            if not selected:
                raise DatasetViewError(
                    "not_materialized", "No materialization identifies the selected snapshot"
                )

        binding = record_binding(self.home, self.instance, selected[0], manager_key=output.manager_key)
        if any(
            record_binding(self.home, self.instance, record, manager_key=output.manager_key) != binding
            for record in selected[1:]
        ):
            raise DatasetViewError(
                "not_materialized", "The selected snapshot has conflicting storage bindings"
            )
        storage, reference = binding
        is_latest = selected[0].storage_id == latest.storage_id
        state = None if is_latest else "stale"
        if target.asset_key[-1] == "dataset_release" and partition is not None:
            from codebench_pipeline.dataframe_io import DataFrameIOManager
            from codebench_pipeline.guarded_publication_certain import RECEIPT, inspect_certain_release
            from codebench_pipeline.stage_implementation import capture_implementation

            if (digest := text_metadata(selected[0], RECEIPT)) is not None:
                dataset_id = self.registry.producing_dataset(partition)
                release = inspect_certain_release(
                    DataFrameIOManager.from_environment(storage), self.registry.current_revision(dataset_id),
                    HumanReviewStore(self.home, implementation=capture_implementation()), dataset_id, selected[0], reference, digest,
                )
                return ArtifactBinding(storage, reference, release.publication_state if is_latest else "stale", output.model)
            dataset_id = self.registry.producing_dataset(partition)
            branch = asset_branch(target.asset_key)
            review_stages = {annotation_stage_id(branch), automatic_stage_id(branch)}
            with HumanReviewStore(self.home).reader() as tx:
                published = tx.last_publication(dataset_id, branch=branch)
                if not is_latest and published is not None:
                    if not any(
                        item.dagster_run_id == selected[0].run_id
                        and item.payload_hash == reference.digest
                        and item.authorization.review_stage in review_stages
                        and not item.authorization.artifact_id
                        and not item.authorization.scope_id
                        for item in tx.list_publications(dataset_id)
                    ):
                        raise DatasetViewError(
                            "not_materialized", "The selected release has no publication receipt"
                        )
            if published is None:
                try:
                    declared = self.registry.location(dataset_id).has_declared_collection
                except FileNotFoundError:
                    declared = True
                if declared:
                    raise DatasetViewError("not_materialized", "This release has no publication receipt")
                return ArtifactBinding(storage, reference, "legacy_unreviewed" if is_latest else "stale", output.model)
            if is_latest:
                if published.dagster_run_id != selected[0].run_id or (
                    reference.format != "parquet" or reference.digest != published.payload_hash
                ):
                    raise DatasetViewError(
                        "not_materialized", "The release does not match its publication receipt"
                    )
                try:
                    current_storage = self.registry.location(dataset_id).storage
                except FileNotFoundError:
                    state = "stale"
                else:
                    if current_storage != storage:
                        state = "stale"
                    else:
                        from codebench_pipeline.publication_inspection import read_inspected_publication

                        release = read_inspected_publication(
                            self.home, dataset_id, self.instance, branch
                        )
                        if release is None or release.reference != reference:
                            raise DatasetViewError(
                                "not_materialized", "The release does not match its publication receipt"
                            )
                        state = release.publication_state
            return ArtifactBinding(storage, reference, state, output.model)

        stats = target.asset_key == ("datasets", "release_stats")
        if is_latest and partition is not None and (stats or output.manager_key == AUDIT_IO_MANAGER):
            resolver = ArtifactCurrentness(self.home, self.instance).native
            if resolver.get_status(records_filter.asset_key, partition) != StaleStatus.FRESH:
                state = "stale"
            elif stats:
                release = self.resolve(ArtifactTarget(asset_key=("datasets", "dataset_release"), partition_key=partition))
                if not isinstance(release, ArtifactBinding) or release.publication_state != "published":
                    state = "stale"
        elif is_latest and output.manager_key != TRAIN_TABLE_IO:
            if ArtifactCurrentness(self.home, self.instance).stale(latest, reference):
                state = "stale"
        return ArtifactBinding(storage, reference, state, output.model)
