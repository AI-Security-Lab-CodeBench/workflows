from pathlib import Path
from tempfile import mkdtemp

from dagster import (
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    AssetsDefinition,
    DataVersion,
    MetadataValue,
    Output,
    ResourceParam,
    asset,
)
from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.agent_trace import graph_log
from codebench_pipeline.batch_labeling import screen_quality_packet
from codebench_pipeline.command_screening import rerank_commands
from codebench_pipeline.config_assets import mapped_input
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import (
    FilteredCommandsTable,
    LabelingAttemptsTable,
    LabelingFailuresTable,
    ProposedAnnotationsTable,
    RerankedCommandsTable,
    model_records,
)
from codebench_pipeline.dataset_asset_types import DATASET_PARTITIONS, TABLE_TYPES
from codebench_pipeline.dataset_records import CandidateRecord, LabelDecision
from codebench_pipeline.finalization_table_asset import (
    FINALIZATION_TABLE_IO,
    LABELING_INPUT,
    PROJECTION_INPUT,
    LabelingInput,
    ProjectionInput,
    projection_output,
)
from codebench_pipeline.finalization_table_io import retain_failed_finalization
from codebench_pipeline.grounding_tables import GuardedLabeling, verify_jury_support, verify_live_support
from codebench_pipeline.labeling_checkpoint_io import LABELING_ATTEMPTS, labeling_generation_identity
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_quality import QualityRating
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.labeling_stage_settings import ProposalRules
from codebench_pipeline.labeling_tables import (
    attempted_machine_labels,
    failures_from_attempts,
    proposed_from_attempts,
)
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError


def bind_labeling(
    partition: str, config: GuardedLabelingConfig, runtime: LabelingRuntime, storage: DataFrameIOManager,
) -> GuardedLabeling:
    settings = config.labeling_attempts
    if settings.batch.uses_guarded_transport:
        paths = runtime.require_current(partition, storage)
        batch = settings.batch.bind_capacity(paths.state_directory, paths.expected_model_path)
    else:
        batch = settings.batch.bind_capacity()
    return GuardedLabeling(config, batch, runtime.execution(settings.model.api_key_env, settings.batch.grounding, batch))


def annotation_assets() -> list[AssetsDefinition]:
    @asset(
        key_prefix=["datasets"], group_name="dataset_finalization", partitions_def=DATASET_PARTITIONS,
        io_manager_key=FINALIZATION_TABLE_IO, hooks={retain_failed_finalization},
        dagster_type=TABLE_TYPES[RerankedCommandsTable],
        ins={
            "deduplicated_commands": AssetIn(key=AssetKey(["datasets", "deduplicated_commands"]),
                                             dagster_type=LABELING_INPUT, input_manager_key=FINALIZATION_TABLE_IO),
            "mapped_config": mapped_input("labeling_attempts", GuardedLabelingConfig, input_manager_key=FINALIZATION_TABLE_IO),
        },
    )
    def reranked_commands(
        context: AssetExecutionContext, deduplicated_commands: LabelingInput, mapped_config: GuardedLabelingConfig,
        dataset_io_manager: ResourceParam[DataFrameIOManager], labeling_runtime: ResourceParam[LabelingRuntime],
    ) -> Output[DataFrame[RerankedCommandsTable]]:
        if deduplicated_commands.attempt is None:
            raise IntegrityError("Screening input hooks did not prepare the attempt")
        signature, root = deduplicated_commands.attempt
        table = deduplicated_commands.cached_ranking
        if table is None:
            settings = mapped_config.labeling_attempts
            policy = settings.batch.priority_screen
            screen = None
            if policy is not None and policy.screening_enabled:
                labeling = bind_labeling(context.partition_key, mapped_config, labeling_runtime, dataset_io_manager)
                scratch = Path(mkdtemp(prefix="dataset-screen-", dir=root))
                deduplicated_commands.scratch = scratch

                def rate_packet(packet: list[CandidateRecord]) -> list[QualityRating]:
                    return screen_quality_packet(packet, mapped_config.rules, settings.model, labeling.batch,
                                                 labeling.execution, settings.max_request_bytes, scratch)

                screen = rate_packet
            with graph_log(context.log.info, labeling_runtime.credential):
                table = rerank_commands(FilteredCommandsTable.validate(deduplicated_commands.commands), mapped_config, screen)
        return Output(table, data_version=DataVersion(signature),
                      metadata={"quality_screen": MetadataValue.json(table.attrs["quality_screen"])})

    @asset(
        key=LABELING_ATTEMPTS,
        group_name="dataset_finalization",
        partitions_def=DATASET_PARTITIONS,
        io_manager_key=FINALIZATION_TABLE_IO,
        hooks={retain_failed_finalization},
        dagster_type=TABLE_TYPES[LabelingAttemptsTable],
        ins={
            "reranked_commands": AssetIn(
                key=AssetKey(["datasets", "reranked_commands"]),
                dagster_type=LABELING_INPUT,
                input_manager_key=FINALIZATION_TABLE_IO,
            ),
            "mapped_config": mapped_input(
                "labeling_attempts", GuardedLabelingConfig, input_manager_key=FINALIZATION_TABLE_IO
            ),
        },
    )
    def labeling_attempts(
        context: AssetExecutionContext,
        reranked_commands: LabelingInput,
        mapped_config: GuardedLabelingConfig,
        dataset_io_manager: ResourceParam[DataFrameIOManager],
        labeling_runtime: ResourceParam[LabelingRuntime],
        labeling_checkpoints: ResourceParam[LabelingCheckpointCache],
    ) -> Output[DataFrame[LabelingAttemptsTable]]:
        if reranked_commands.attempt is None:
            raise IntegrityError("Labeling input hooks did not prepare the attempt")
        signature, scratch_root = reranked_commands.attempt
        labeling = bind_labeling(context.partition_key, mapped_config, labeling_runtime, dataset_io_manager)
        batch = labeling.batch
        expected_model_path = batch.require_capacity().expected_model_path if batch.uses_guarded_transport else None
        identity = labeling_generation_identity(context.partition_key, signature, expected_model_path)
        commands = reranked_commands.commands
        scratch = Path(mkdtemp(prefix="dataset-inference-", dir=scratch_root))
        reranked_commands.scratch = scratch
        with graph_log(context.log.info, labeling_runtime.credential):
            table = LabelingAttemptsTable.validate(
                labeling.attempts_for_generation(commands, scratch, labeling_checkpoints, identity)
            )
        table.attrs = {**commands.attrs, **table.attrs}
        verify_live_support(table, batch.grounding)
        metadata = TypeAdapter(dict[str, JsonValue])
        context.add_output_metadata(
            {
                key: MetadataValue.json(metadata.validate_python(table.attrs[key]))
                for key in ("labeling_coverage", "labeling_quota")
                if key in table.attrs
            }
        )
        return Output(table, data_version=DataVersion(signature))

    attempts_edge = AssetIn(
        key=AssetKey(["datasets", "labeling_attempts"]),
        input_manager_key=FINALIZATION_TABLE_IO,
        dagster_type=PROJECTION_INPUT,
    )

    @asset(
        key_prefix=["datasets"],
        group_name="dataset_building",
        partitions_def=DATASET_PARTITIONS,
        io_manager_key=FINALIZATION_TABLE_IO,
        dagster_type=TABLE_TYPES[ProposedAnnotationsTable],
        hooks={retain_failed_finalization},
        ins={
            "labeling_attempts": attempts_edge,
            "mapped_config": mapped_input(
                "proposed_annotations", ProposalRules, input_manager_key=FINALIZATION_TABLE_IO
            ),
        },
    )
    def proposed_annotations(
        labeling_attempts: ProjectionInput,
        mapped_config: ProposalRules,
    ) -> Output[DataFrame[ProposedAnnotationsTable]]:
        if labeling_attempts.cached is not None:
            verify_jury_support(labeling_attempts.attempts, expected_binding=mapped_config.expected_jury_binding)
            cached = model_records(labeling_attempts.cached, LabelDecision)
            if {label.candidate_id: label for label in cached} != attempted_machine_labels(
                labeling_attempts.attempts
            ):
                raise IntegrityError("Cached proposal machine labels differ from labeling attempts")
        return projection_output(
            labeling_attempts,
            ProposedAnnotationsTable,
            lambda attempts: proposed_from_attempts(attempts, mapped_config),
        )

    @asset(
        key_prefix=["datasets"],
        group_name="dataset_building",
        partitions_def=DATASET_PARTITIONS,
        io_manager_key=FINALIZATION_TABLE_IO,
        dagster_type=TABLE_TYPES[LabelingFailuresTable],
        hooks={retain_failed_finalization},
        ins={"labeling_attempts": attempts_edge},
    )
    def labeling_failures(
        labeling_attempts: ProjectionInput,
    ) -> Output[DataFrame[LabelingFailuresTable]]:
        return projection_output(labeling_attempts, LabelingFailuresTable, failures_from_attempts)

    return [
        reranked_commands,
        labeling_attempts,
        proposed_annotations,
        labeling_failures,
    ]
