from typing import Final, Literal

import pandas as pd
import pandera.pandas as pa
from dagster import (
    AssetExecutionContext,
    AssetKey,
    InputContext,
    MetadataValue,
    input_manager,
)
from dagster_pandera import pandera_schema_to_dagster_type
from pandera.typing import DataFrame, Series
from pydantic import BaseModel

from codebench_pipeline.config_assets import ConfigRunIOManager
from codebench_pipeline.dataframe_io import DataFrameIOManager, materialized_reference
from codebench_pipeline.finalization_cache_reuse import materialization_attempt_succeeded
from codebench_pipeline.input_provenance import (
    current_materialization,
    input_materialization,
    producer_run_id,
)
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_construction import Construction
from codebench_pipeline.rules_contracts import LearnedBundle
from codebench_pipeline.rules_corpus import Corpus, build_corpus
from codebench_pipeline.rules_learning import CaptureResult, DedupResult
from codebench_pipeline.rules_metrics import HeldOutMetrics, TrainFingerprint
from codebench_pipeline.rules_patterns import PatternCapture
from codebench_pipeline.rules_report_examples import ReportEvidence
from codebench_pipeline.rules_settings import (
    RULES_CONFIG_IO,
    LearningPins,
)
from codebench_pipeline.split_schema import SplitRowsTable
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.train_assets import TRAIN_TABLE_IO, Split
from codebench_pipeline.typed_config import ConfigArtifact

RULES_EVAL_KEY: Final = AssetKey(["codebench", "rules_eval"])
RULES_EVIDENCE_DIGEST: Final = "codebench/private_evidence_digest"


class RulesCaptureArtifact(ConfigArtifact):
    category: str
    sources_digest: Digest
    guide_sha256: Digest
    inference_digest: Digest
    result: CaptureResult


class RulesDedupArtifact(ConfigArtifact):
    pins: LearningPins
    result: DedupResult


class FinalizedRules(ConfigArtifact):
    pins: LearningPins
    bundle: LearnedBundle
    bundle_sha256: Digest
    training: TrainFingerprint
    train_evidence: ReportEvidence | None = None
    train_scope: Literal["sample", "full"] = "sample"
    train_sources_digest: Digest | None = None
    pattern_guide_sha256: Digest | None = None
    construction_prompt_sha256: Digest | None = None
    finalization_policy_version: int | None = None


@input_manager(required_resource_keys={TRAIN_TABLE_IO})
def rules_corpus_input(context: InputContext) -> Corpus:
    tables = context.resources.train_table_io
    if not isinstance(tables, DataFrameIOManager) or tables.registered_revision is None:
        raise IntegrityError("Rules inputs require registered split storage")
    record = input_materialization(context)
    upstream = context.upstream_output
    if record is None or not materialization_attempt_succeeded(
        context.instance, record,
        output_name="result" if upstream is None or producer_run_id(upstream) is None else upstream.name,
        retry_number="native", manager_keys=frozenset({TRAIN_TABLE_IO}),
    ):
        raise IntegrityError("Rules inputs require a successfully materialized split table")
    split: Split
    match context.asset_key.path:
        case ["train", "merged_rows"]:
            split = "train"
        case ["test", "merged_rows"]:
            split = "test"
        case _:
            raise IntegrityError("Rules inputs must be a declared split table")
    reference = materialized_reference(context.instance, record)
    frame = tables.read_version(reference)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise IntegrityError(f"Rules require a nonempty {split} table")
    return build_corpus(SplitRowsTable.validate(frame), split=split, digest=reference.digest)


@input_manager(required_resource_keys={RULES_CONFIG_IO})
def rules_construction_inputs(context: InputContext) -> dict[str, Construction | None]:
    return _materialized_category_inputs(context, Construction)


@input_manager(required_resource_keys={RULES_CONFIG_IO})
def rules_pattern_inputs(context: InputContext) -> dict[str, PatternCapture | None]:
    return _materialized_category_inputs(context, PatternCapture)


def _materialized_category_inputs[Artifact: ConfigArtifact](
    context: InputContext, contract: type[Artifact],
) -> dict[str, Artifact | None]:
    manager = context.resources.config_run_io_manager
    if not isinstance(manager, ConfigRunIOManager):
        raise IntegrityError("Rules category inputs require private run storage")
    artifacts: dict[str, Artifact | None] = {}
    for category in context.asset_partition_keys:
        record = current_materialization(context.instance, context.asset_key, category)
        if record is not None and materialization_attempt_succeeded(
            context.instance, record, output_name="result", retry_number="native"
        ):
            try:
                artifacts[category] = manager.materialized_scope(record, contract)
            except (IntegrityError, FileNotFoundError, ValueError):
                artifacts[category] = None
    return artifacts


class RulesMetricsTable(pa.DataFrameModel):
    """Aggregate holdout measurements; undefined ratios have a null value."""

    cohort: Series[str]
    axis: Series[str]
    label: Series[str]
    metric: Series[str]
    value: Series[float] = pa.Field(nullable=True, ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        ordered = True


RULES_METRICS_TYPE: Final = pandera_schema_to_dagster_type(RulesMetricsTable)


def aggregate_holdout(metrics: HeldOutMetrics) -> DataFrame[RulesMetricsTable]:
    measurements: list[tuple[str, str, str, str, int | float | None]] = [
        ("overall", "overlap", "", "rows", metrics.contaminated_rows),
        ("overall", "overlap", "", "unique_commands", metrics.contaminated_commands),
    ]
    for cohort, summary in (
        ("overall", metrics.overall),
        ("uncontaminated", metrics.uncontaminated),
        ("trained", metrics.trained),
        ("unseen", metrics.unseen),
    ):
        measurements.extend((
            (cohort, "outcome", "", "support", summary.support),
            (cohort, "outcome", "", "correct", summary.correct),
            (cohort, "outcome", "", "wrong", summary.wrong),
            (cohort, "outcome", "", "matched", summary.correct + summary.wrong),
            (cohort, "outcome", "", "exact_match_ratio", summary.precision),
            (cohort, "outcome", "", "abstain", summary.abstain),
            (cohort, "outcome", "", "error", summary.error),
            (cohort, "outcome", "", "precision", summary.precision),
            (cohort, "outcome", "", "coverage", summary.coverage),
            (cohort, "outcome", "", "recall", summary.recall),
        ))
    for cohort, classes in (("overall", metrics.classes), *metrics.cohort_classes.items()):
        for axis in ("category", "risk", "severity", "action"):
            field_classes = [item for item in classes if item.axis == axis]
            matched = sum(item.predicted for item in field_classes)
            correct = sum(item.true_positive for item in field_classes)
            measurements.append((cohort, "field", axis, "exact_match_ratio", correct / matched if matched else None))
        for item in classes:
            measurements.extend((
                (cohort, item.axis, item.value, "support", item.support),
                (cohort, item.axis, item.value, "negative_support", item.negative_support),
                (cohort, item.axis, item.value, "predicted", item.predicted),
                (cohort, item.axis, item.value, "true_positive", item.true_positive),
                (cohort, item.axis, item.value, "false_positive", item.false_positive),
                (cohort, item.axis, item.value, "precision", item.precision),
                (cohort, item.axis, item.value, "coverage", item.coverage),
                (cohort, item.axis, item.value, "recall", item.recall),
                (cohort, item.axis, item.value, "fpr", item.fpr),
                (cohort, item.axis, item.value, "hard_roc_auc", item.hard_roc_auc),
            ))
    frame = pd.DataFrame(measurements, columns=["cohort", "axis", "label", "metric", "value"])
    frame["value"] = frame["value"].astype("float64")
    return RulesMetricsTable.validate(frame)


def holdout_chart(metrics: HeldOutMetrics) -> str:
    lines = ["```text", "Outcomes by holdout cohort (bar length = cohort share)", ""]
    for name, summary in (
        ("Overall", metrics.overall),
        ("Uncontaminated", metrics.uncontaminated),
        ("Trained categories", metrics.trained),
        ("Unseen categories", metrics.unseen),
    ):
        lines.append(f"{name} (n={summary.support})")
        for label, count in (
            ("Correct", summary.correct), ("Wrong", summary.wrong),
            ("Abstain", summary.abstain), ("Error", summary.error),
        ):
            bar = "█" * max(1, round(count / summary.support * 30)) if count else ""
            lines.append(f"  {label:<8} {count:>6}  {bar}")
        lines.append("")
    return "\n".join([*lines, "```"])


def record_rules_evidence(context: AssetExecutionContext, evidence: BaseModel) -> str:
    manager = context.resources.config_run_io_manager
    if not isinstance(manager, ConfigRunIOManager):
        raise IntegrityError("Rules evidence requires private run storage")
    partition = context.partition_key if context.has_partition_key else None
    path = manager.run_output_path(context.run.run_id, context.asset_key, partition)
    payload = evidence.model_dump_json().encode()
    manager.write_private(path.with_name(f"{path.name}.attempt-{context.retry_number}.evidence.json"), payload, exclusive=True)
    digest = sha256(payload)
    context.add_output_metadata({RULES_EVIDENCE_DIGEST: MetadataValue.text(digest)})
    return digest
