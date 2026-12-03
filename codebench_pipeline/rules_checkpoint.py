"""Replay a frozen benchmark on both complete split assets, without publishing an enforcement policy."""

from dagster import AssetExecutionContext, AssetIn, AssetKey, Config, MetadataValue, Output, asset
from dagster_pandera import pandera_schema_to_dagster_type
from pandera.typing import DataFrame
from pydantic import Field

from codebench_pipeline.config_assets import mapped_input, mapping_type
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_artifacts import (
    RULES_METRICS_TYPE,
    RulesMetricsTable,
    aggregate_holdout,
    record_rules_evidence,
)
from codebench_pipeline.rules_checkpoint_runtime import CheckpointRuntime
from codebench_pipeline.rules_contracts import Bundle
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import evaluate_corpus
from codebench_pipeline.rules_metrics import TrainFingerprint, score_holdout
from codebench_pipeline.rules_report_asset import RulesReportTable, publish_report
from codebench_pipeline.rules_report_examples import ReportEvidence, report_evidence
from codebench_pipeline.rules_settings import (
    RULES_CONFIG_IO,
    RULES_EVALUATION_GROUP,
    RULES_PARTITIONS,
    RulesEvalSettings,
)
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.train_assets import TRAIN_TABLE_IO
from codebench_pipeline.typed_config import ConfigArtifact

_CHECKPOINT = AssetKey(["codebench", "rules_checkpoint_train"])
_METRICS = AssetKey(["codebench", "rules_checkpoint_eval"])


class CheckpointConfig(Config):
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")


class BenchmarkCheckpoint(ConfigArtifact):
    bundle: Bundle
    bundle_sha256: Digest
    runtime: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    train_digest: Digest
    test_digest: Digest
    selection_sha256: Digest


class CheckpointReplay(ConfigArtifact):
    checkpoint: BenchmarkCheckpoint
    fingerprint: TrainFingerprint
    fit: ReportEvidence


@asset(
    key=_CHECKPOINT,
    group_name=RULES_EVALUATION_GROUP,
    partitions_def=RULES_PARTITIONS,
    required_resource_keys={TRAIN_TABLE_IO, RULES_CONFIG_IO, "checkpoint_runtime"},
    io_manager_key=RULES_CONFIG_IO,
    dagster_type=mapping_type(CheckpointReplay),
    ins={
        "train": AssetIn(
            key=AssetKey(["train", "merged_rows"]),
            dagster_type=mapping_type(Corpus),
            input_manager_key="rules_corpus_input",
        ),
        "settings": mapped_input("rules_eval", RulesEvalSettings),
    },
)
def rules_checkpoint_train(
    context: AssetExecutionContext,
    config: CheckpointConfig,
    train: Corpus,
    settings: RulesEvalSettings,
) -> Output[CheckpointReplay]:
    manager = context.resources.train_table_io
    if not isinstance(manager, DataFrameIOManager):
        raise IntegrityError("Missing registered checkpoint storage")
    store = manager.object_store()
    payload = store.read(f"rules-checkpoints/{config.digest}.json")
    if sha256(payload) != config.digest:
        raise IntegrityError("Frozen checkpoint digest mismatch")
    spec = BenchmarkCheckpoint.model_validate_json(payload)
    if (
        train.split != "train"
        or train.digest != spec.train_digest
        or spec.train_digest == spec.test_digest
        or train.category_sources_digests != settings.train_sources.category_digests
        or sha256(spec.bundle.model_dump_json().encode()) != spec.bundle_sha256
        or sha256(store.read(f"rules-checkpoints/{spec.selection_sha256}.json")) != spec.selection_sha256
    ):
        raise IntegrityError("Checkpoint, selection or train lineage mismatch")
    runtime: CheckpointRuntime = context.resources.checkpoint_runtime
    receipt = evaluate_corpus(runtime.client(settings.runtime.base_url, spec.runtime), spec.bundle, train)
    record_rules_evidence(context, receipt)
    return Output(
        CheckpointReplay(
            checkpoint=spec,
            fingerprint=TrainFingerprint.from_corpus(train),
            fit=report_evidence(receipt, spec.bundle),
        ),
        metadata={
            "Checkpoint digest": config.digest,
            "Bundle digest": spec.bundle_sha256,
            "Train rows": len(train.rows),
            "Purpose": "Frozen benchmark replay",
        },
    )


@asset(
    key=_METRICS,
    group_name=RULES_EVALUATION_GROUP,
    partitions_def=RULES_PARTITIONS,
    required_resource_keys={RULES_CONFIG_IO, "checkpoint_runtime"},
    io_manager_key=TRAIN_TABLE_IO,
    dagster_type=RULES_METRICS_TYPE,
    ins={
        "replay": AssetIn(key=_CHECKPOINT, dagster_type=mapping_type(CheckpointReplay)),
        "settings": mapped_input("rules_eval", RulesEvalSettings),
        "test": AssetIn(
            key=AssetKey(["test", "merged_rows"]),
            dagster_type=mapping_type(Corpus),
            input_manager_key="rules_corpus_input",
        ),
    },
)
def rules_checkpoint_eval(
    context: AssetExecutionContext,
    replay: CheckpointReplay,
    settings: RulesEvalSettings,
    test: Corpus,
) -> Output[DataFrame[RulesMetricsTable]]:
    spec = replay.checkpoint
    if (
        test.split != "test"
        or test.digest != spec.test_digest
        or test.category_sources_digests != settings.test_sources.category_digests
    ):
        raise IntegrityError("Checkpoint test lineage mismatch")
    runtime: CheckpointRuntime = context.resources.checkpoint_runtime
    receipt = evaluate_corpus(runtime.client(settings.runtime.base_url, spec.runtime), spec.bundle, test)
    record_rules_evidence(context, receipt)
    table = aggregate_holdout(score_holdout(receipt, replay.fingerprint))
    evidence = report_evidence(receipt, spec.bundle)
    table.attrs.update(
        test_evidence=evidence.model_dump(mode="json"), train_evidence=replay.fit.model_dump(mode="json")
    )
    return Output(
        table,
        metadata={
            "Bundle digest": spec.bundle_sha256,
            "Test rows": len(test.rows),
            "Exact matches": evidence.correct,
            "Matched": evidence.matched,
            "Report": MetadataValue.url("/assets/codebench/rules_checkpoint_report?view=data"),
        },
    )


@asset(
    key=AssetKey(["codebench", "rules_checkpoint_report"]),
    group_name=RULES_EVALUATION_GROUP,
    partitions_def=RULES_PARTITIONS,
    required_resource_keys={TRAIN_TABLE_IO},
    io_manager_key=TRAIN_TABLE_IO,
    ins={"metrics": AssetIn(key=_METRICS, dagster_type=RULES_METRICS_TYPE)},
    dagster_type=pandera_schema_to_dagster_type(RulesReportTable),
)
def rules_checkpoint_report(
    context: AssetExecutionContext,
    metrics: DataFrame[RulesMetricsTable],
) -> Output[DataFrame[RulesReportTable]]:
    return publish_report(context, metrics)
