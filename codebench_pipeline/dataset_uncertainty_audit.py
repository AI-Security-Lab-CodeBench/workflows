from dagster import Output, ResourceParam, asset
from pandera.typing import DataFrame

from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import ProposedAnnotationsTable
from codebench_pipeline.dataset_asset_types import DATASET_PARTITIONS, TABLE_TYPES, table_input
from codebench_pipeline.dataset_branches import AUDIT_GROUP
from codebench_pipeline.finalization_publication import TABLE_REGISTRATION_METADATA
from codebench_pipeline.storage import IntegrityError


@asset(
    key_prefix=["datasets"],
    group_name=AUDIT_GROUP,
    partitions_def=DATASET_PARTITIONS,
    io_manager_key="dataset_io_manager",
    dagster_type=TABLE_TYPES[ProposedAnnotationsTable],
    ins={"proposed_annotations": table_input("proposed_annotations", ProposedAnnotationsTable)},
)
def uncertain_candidates(
    proposed_annotations: DataFrame[ProposedAnnotationsTable],
    dataset_io_manager: ResourceParam[DataFrameIOManager],
) -> Output[DataFrame[ProposedAnnotationsTable]]:
    """Audit original labels before deduplication, category filtering or release caps."""
    revision = dataset_io_manager.registered_revision
    if revision is None:
        raise IntegrityError("Audit requires registered annotations")
    confidences = ["category_confidence", "risk_confidence", "severity_confidence", "class_confidence"]
    all_high = proposed_annotations[confidences].isin(["high"]).all(axis=1)
    uncertain = ~all_high | proposed_annotations["decision"].eq("needs_review")
    rows = proposed_annotations.loc[uncertain].reset_index(drop=True)
    return Output(
        ProposedAnnotationsTable.validate(rows),
        metadata={"cache_hit": False, TABLE_REGISTRATION_METADATA: revision},
    )
