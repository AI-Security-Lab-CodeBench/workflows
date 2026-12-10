from collections import Counter
from typing import Optional

import pandas as pd
import pandera.pandas as pa
from dagster import (
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    InputContext,
    MetadataValue,
    Output,
    PythonObjectDagsterType,
    asset,
    input_manager,
)
from dagster_pandera import pandera_schema_to_dagster_type
from pandera.typing import DataFrame, Series
from pydantic import BaseModel, Field, NonNegativeInt

from codebench_pipeline.bashguard_audit import AUDIT_STAGE, BashGuardAuditTable
from codebench_pipeline.bashguard_audit_asset import AUDIT_IO_MANAGER
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import LabelingFailuresTable, ProposedAnnotationsTable, StrictTable
from codebench_pipeline.dataset_asset_types import DATASET_PARTITIONS, TABLE_TYPES
from codebench_pipeline.dataset_branches import CRAWL_GROUP
from codebench_pipeline.finalization_publication import TABLE_REGISTRATION_METADATA
from codebench_pipeline.guarded_publication_certain import CERTAIN_RELEASE_IO, CertainReleaseIO
from codebench_pipeline.input_provenance import input_materialization
from codebench_pipeline.object_store import sha256
from codebench_pipeline.release_stats_report import render_stats_report
from codebench_pipeline.storage import IntegrityError


class RiskCount(BaseModel):
    name: str
    total: NonNegativeInt
    actions: dict[str, NonNegativeInt] = Field(alias="class")


class ReleaseSummary(BaseModel):
    category_id: str
    category: str
    records: NonNegativeInt
    by_risk: dict[str, RiskCount]


@input_manager(required_resource_keys={CERTAIN_RELEASE_IO})
def release_summary(context: InputContext) -> ReleaseSummary:
    """Bind the zero-inclusive statistics.json to the same guarded release as the Parquet."""
    reader: CertainReleaseIO = context.resources.certain_release_io
    table = reader.load_input(context)
    event = input_materialization(context)
    if not isinstance(table, pd.DataFrame) or event is None:
        raise IntegrityError("Release statistics require a published release table")
    manager = reader.manager
    prefix = f"releases/{manager.registered_dataset_id}/dataset/{event.run_id}"
    summary = ReleaseSummary.model_validate_json(manager.object_store().read(f"{prefix}/statistics.json"))
    expected = Counter({f"{risk} {item.name}": item.total for risk, item in summary.by_risk.items()})
    expected_actions = Counter({
        (f"{risk} {item.name}", action): count
        for risk, item in summary.by_risk.items() for action, count in item.actions.items()
    })
    if (
        summary.category_id != context.asset_partition_key
        or summary.records != len(table)
        or not table["category"].eq(summary.category).all()
        or Counter(table["risk"].tolist()) != expected
        or Counter(zip(table["risk"].tolist(), table["class"].tolist(), strict=True)) != expected_actions
    ):
        raise IntegrityError("Published category statistics differ from the release rows")
    return summary


class ReleaseStatsTable(StrictTable):
    series: Series[str]
    label: Series[str]
    count: Series[int] = pa.Field(ge=0)
    report_url: Series[str]
    subrisk: Optional[Series[str]] = pa.Field(nullable=True)


def audit_input(stage: str, schema: type[pa.DataFrameModel]) -> AssetIn:
    return AssetIn(
        key=AssetKey(["datasets", stage]), dagster_type=TABLE_TYPES[schema],
        input_manager_key=AUDIT_IO_MANAGER,
    )


@asset(
    key=["datasets", "release_stats"],
    group_name=f"{CRAWL_GROUP}/stats",
    partitions_def=DATASET_PARTITIONS,
    ins={
        "release": AssetIn(
            key=AssetKey(["datasets", "dataset_release"]), input_manager_key="release_summary",
            dagster_type=PythonObjectDagsterType(ReleaseSummary, name="PublishedReleaseSummary"),
        ),
        "syntax": audit_input(AUDIT_STAGE, BashGuardAuditTable),
        "uncertain": audit_input("uncertain_candidates", ProposedAnnotationsTable),
        "failures": audit_input("labeling_failures", LabelingFailuresTable),
    },
    io_manager_key="dataset_io_manager",
    required_resource_keys={"dataset_io_manager", "chart_stylesheet"},
    dagster_type=pandera_schema_to_dagster_type(ReleaseStatsTable),
)
def release_stats(
    context: AssetExecutionContext,
    release: ReleaseSummary,
    syntax: DataFrame[BashGuardAuditTable],
    uncertain: DataFrame[ProposedAnnotationsTable],
    failures: DataFrame[LabelingFailuresTable],
) -> Output[DataFrame[ReleaseStatsTable]]:
    """Published category, risk and within-risk action counts, with separate crawl audit charts."""
    counts = {
        "category": {release.category: release.records},
        "risk": {f"{key} {item.name}": item.total for key, item in release.by_risk.items()},
        "syntax": dict(sorted(Counter[str](syntax["status"].tolist()).items())),
        "uncertainty": dict(sorted(Counter[str](uncertain["risk_id"].tolist()).items())),
        "failures": dict(sorted(Counter[str](failures["failure_code"].tolist()).items())),
    }
    manager: DataFrameIOManager = context.resources.dataset_io_manager
    revision = manager.registered_revision
    if revision is None:
        raise IntegrityError("Release statistics require a pinned registration")
    actions = {f"{key} {item.name}": item.actions for key, item in release.by_risk.items()}
    document = render_stats_report(release.category_id, counts, actions, context.resources.chart_stylesheet).encode()
    digest = sha256(document)
    uri = manager.object_store().write(f"reports/release-stats/{digest}.html", document)
    url = f"/codebench/api/reports/release-stats/{manager.registered_dataset_id}/{revision}/{digest}.html"
    rows = [
        {"series": series, "label": label, "count": count, "subrisk": None}
        for series, values in counts.items() for label, count in values.items()
    ]
    rows.extend(
        {"series": "action", "label": action, "count": count, "subrisk": risk}
        for risk, values in actions.items() for action, count in values.items()
    )
    table = pd.DataFrame(rows).assign(report_url=url)
    return Output(ReleaseStatsTable.validate(table), metadata={
        "Open release charts": MetadataValue.url(url), "HTML object": uri, "HTML SHA-256": digest,
        "Released rows": release.records, TABLE_REGISTRATION_METADATA: revision,
        **{f"Audit: {key}": MetadataValue.url(f"{url}#{key}") for key in ("syntax", "uncertainty", "failures")},
    })
