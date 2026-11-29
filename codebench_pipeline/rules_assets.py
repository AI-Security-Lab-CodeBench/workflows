from collections.abc import Callable
from hashlib import sha256
from typing import Final

from dagster import (
    AllPartitionMapping,
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    AssetSelection,
    Config,
    DataVersion,
    Failure,
    MetadataValue,
    Output,
    PythonObjectDagsterType,
    SpecificPartitionsPartitionMapping,
    TextMetadataValue,
    asset,
)
from pandera.typing import DataFrame

from codebench_pipeline.agent_trace import graph_log
from codebench_pipeline.config_assets import (
    current_configuration_record,
    mapped_input,
    mapping_key,
    mapping_type,
)
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.rules_agents import RuleAgent
from codebench_pipeline.rules_artifacts import (
    RULES_EVAL_KEY,
    RULES_EVIDENCE_DIGEST,
    RULES_METRICS_TYPE,
    FinalizedRules,
    RulesCaptureArtifact,
    RulesDedupArtifact,
    RulesMetricsTable,
    aggregate_holdout,
    holdout_chart,
    load_capture_attempt,
    record_rules_evidence,
)
from codebench_pipeline.rules_capture_grounding import CaptureGrounding
from codebench_pipeline.rules_construction import CONSTRUCTION_PROMPT_DIGEST, Construction, construct_rules
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import BashguardClient, evaluate_corpus, freeze_learned_bundle
from codebench_pipeline.rules_finalization import FINALIZATION_POLICY_VERSION, verify_rules
from codebench_pipeline.rules_learning import capture_rules, deduplicate_rules
from codebench_pipeline.rules_metrics import TrainFingerprint, score_holdout
from codebench_pipeline.rules_patterns import PATTERN_GUIDE_DIGEST, PatternCapture, capture_patterns
from codebench_pipeline.rules_registration_config import SplitPin
from codebench_pipeline.rules_report_asset import rules_eval_report
from codebench_pipeline.rules_sample_assets import (
    current_merge_digest,
    require_frozen_train_source,
    require_sample,
    rules_test_sample,
    rules_train_sample,
    sample_input,
    sample_scope,
    sources_digest,
)
from codebench_pipeline.rules_sampling import RulesSample
from codebench_pipeline.rules_settings import (
    CAPTURE_PARTITIONS,
    RULES_CONFIG_IO,
    RULES_GROUP,
    RULES_PARTITIONS,
    AgentSettings,
    LearningPins,
    RulesCaptureSettings,
    RulesConstructionSettings,
    RulesDedupSettings,
    RulesEvalSettings,
    RulesFullFinalizeSettings,
    RulesPatternSettings,
)
from codebench_pipeline.storage import IntegrityError, fingerprint
from codebench_pipeline.train_assets import TRAIN_TABLE_IO

_CAPTURE_KEY: Final = AssetKey(["codebench", "rules_capture"])
_DEDUP_KEY: Final = AssetKey(["codebench", "rules_dedup"])
_FINAL_KEY: Final = AssetKey(["codebench", "rules_finalize"])
_PATTERNS_KEY: Final = AssetKey(["codebench", "patterns_capture"])
_CONSTRUCTION_KEY: Final = AssetKey(["codebench", "rules_construction"])
_TRAIN_KEY: Final = AssetKey(["train", "merged_rows"])
_PATTERNS_TYPE: Final = mapping_type(PatternCapture)
_CONSTRUCTION_TYPE: Final = mapping_type(Construction)
_CONSTRUCTION_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesConstructionInputs")
_CAPTURE_TYPE: Final = PythonObjectDagsterType(RulesCaptureArtifact, name="RulesCaptureArtifact")
_CAPTURE_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesCaptureInputs")
_DEDUP_TYPE: Final = PythonObjectDagsterType(RulesDedupArtifact, name="RulesDedupArtifact")
_FINAL_TYPE: Final = PythonObjectDagsterType(FinalizedRules, name="FinalizedRules")


class RulesCaptureConfig(Config):
    resume_run: str | None = None


def _agent(context: AssetExecutionContext, settings: AgentSettings, guide_sha256: str) -> RuleAgent:
    credential: Callable[[str], str] = context.resources.rules_model_environment
    key = settings.model.api_key_env
    return RuleAgent(
        model=settings.model,
        backend_revision=settings.backend_revision,
        guide=settings.guide,
        guide_sha256=guide_sha256,
        max_request_bytes=settings.max_request_bytes,
        api_key=credential(key) if key is not None else None,
    )


def _full_train_input(*, category_partitioned: bool = False) -> AssetIn:
    return AssetIn(
        key=_TRAIN_KEY, dagster_type=mapping_type(Corpus), input_manager_key="rules_corpus_input",
        partition_mapping=SpecificPartitionsPartitionMapping([CODEBENCH_DATASET_ID]) if category_partitioned else None,
    )


@asset(
    key=_PATTERNS_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "patterns_capture"},
    partitions_def=CAPTURE_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={"rules_model_environment", RULES_CONFIG_IO},
    dagster_type=_PATTERNS_TYPE,
    ins={
        "settings": mapped_input("patterns_capture", RulesPatternSettings),
        "sample": sample_input("train", for_capture=True),
        "train": _full_train_input(category_partitioned=True),
    },
)
def patterns_capture(
    context: AssetExecutionContext, settings: RulesPatternSettings, sample: RulesSample, train: Corpus,
) -> Output[PatternCapture]:
    """Discover requirements from seeds and independently search the complete merged train."""
    require_sample(
        context.instance, sample, "train", settings.train_sample.sources, settings.train_sample.selection,
        required_categories=settings.train_sample.required_categories,
    )
    if train.split != "train" or train.digest != sample.source_digest:
        raise IntegrityError("Capture seeds and full train must identify the same snapshot")
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    if settings.category != context.partition_key:
        raise IntegrityError("Pattern settings do not agree with their partition")
    environment: Callable[[str], str] = context.resources.rules_model_environment
    with graph_log(context.log.info, environment):
        result = capture_patterns(
            train, sample, settings.category, client, _agent(context, settings.agent, PATTERN_GUIDE_DIGEST),
            settings.agent.inference_digest,
        )
    if any(run.status != "finished" for run in result.runs):
        digest = record_rules_evidence(context, result)
        raise Failure("Pattern capture did not complete all seed groups", metadata={RULES_EVIDENCE_DIGEST: digest})
    return Output(result, data_version=DataVersion(fingerprint(result.model_dump_json())), metadata={
        "requirements": len(result.requirements),
        "verified requirements": sum(req.receipt.status == "verified" for req in result.requirements),
        "Train rows": result.train_rows,
        "Train digest": result.train_digest,
    })


@asset(
    key=_CONSTRUCTION_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "rules_construction"},
    partitions_def=CAPTURE_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={"rules_model_environment", RULES_CONFIG_IO},
    dagster_type=_CONSTRUCTION_TYPE,
    ins={
        "settings": mapped_input("rules_construction", RulesConstructionSettings),
        "capture": AssetIn(key=_PATTERNS_KEY, dagster_type=_PATTERNS_TYPE),
    },
)
def rules_construction(
    context: AssetExecutionContext, settings: RulesConstructionSettings, capture: PatternCapture,
) -> Output[Construction]:
    """Author and preview rule packages for verified requirements using their masked witnesses."""
    if (
        settings.category != context.partition_key or settings.category != capture.category
        or capture.parser_version != settings.runtime.version
        or capture.train_digest != current_merge_digest(context.instance, "train")
    ):
        raise IntegrityError("Requirements disagree with the selected category, parser, or current train")
    environment: Callable[[str], str] = context.resources.rules_model_environment
    with graph_log(context.log.info, environment):
        result = construct_rules(
            capture, sha256(capture.model_dump_json().encode()).hexdigest(),
            BashguardClient(settings.runtime.base_url, settings.runtime.version),
            _agent(context, settings.agent, settings.guide_sha256), settings.agent.inference_digest,
        )
    if any(decision.run.status != "finished" or decision.finish is None for decision in result.decisions):
        digest = record_rules_evidence(context, result)
        raise Failure("Rule construction could not reach a decision", metadata={RULES_EVIDENCE_DIGEST: digest})
    return Output(result, data_version=DataVersion(fingerprint(result.model_dump_json())), metadata={
        "requirements": len(result.decisions),
        "implemented requirements": sum(bool(decision.candidates) for decision in result.decisions),
        "candidate rules": sum(len(decision.candidates) for decision in result.decisions),
        "Train digest": capture.train_digest,
    })


@asset(
    key=_CAPTURE_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "rules_capture"},
    partitions_def=CAPTURE_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={"rules_model_environment", "labeling_runtime", RULES_CONFIG_IO},
    dagster_type=_CAPTURE_TYPE,
    ins={
        "settings": mapped_input("rules_capture", RulesCaptureSettings),
        "sample": sample_input("train", for_capture=True),
    },
)
def rules_capture(
    context: AssetExecutionContext, config: RulesCaptureConfig, settings: RulesCaptureSettings, sample: RulesSample,
) -> Output[RulesCaptureArtifact]:
    """Teach one category and gate each rule on its projection of the global train sample."""
    require_sample(
        context.instance, sample, "train", settings.train_sample.sources, settings.train_sample.selection,
        required_categories=settings.train_sample.required_categories,
    )
    train = sample.for_capture(settings.category)
    source = config.resume_run
    resume = load_capture_attempt(context, settings, source) if source is not None else None
    if resume is not None and resume.corpus_digest != train.digest:
        raise IntegrityError("Capture resume evidence does not match the current train sample")
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    runtime: LabelingRuntime = context.resources.labeling_runtime
    with graph_log(context.log.info, runtime.credential):
        result = capture_rules(
            _agent(context, settings.agent, settings.guide_sha256), train, client, category=settings.category, resume=resume,
            grounding=CaptureGrounding(settings.grounding, runtime.execution(None, settings.grounding).grounding),
        )
    if not result.complete:
        digest = record_rules_evidence(context, result)
        failures = sorted({
            diagnostic.code for batch in result.batches for diagnostic in batch.run.diagnostics
        } | {batch.run.status for batch in result.batches if batch.run.status != "finished"})
        raise Failure(
            f"Category capture did not finish every selected batch: {', '.join(failures)}",
            metadata={RULES_EVIDENCE_DIGEST: digest},
        )
    return Output(
        RulesCaptureArtifact(
            category=settings.category, sources_digest=settings.sources_digest, guide_sha256=settings.guide_sha256,
            inference_digest=settings.agent.inference_digest,
            result=result,
        ),
        metadata={
            "rules": len(result.packages), "batches": len(result.batches), "category digest": train.digest,
            **({"resumed from run": source} if source is not None else {}),
        },
    )


@asset(
    key=_DEDUP_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "rules_dedup"},
    partitions_def=RULES_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={"rules_model_environment", RULES_CONFIG_IO},
    dagster_type=_DEDUP_TYPE,
    ins={
        "settings": mapped_input("rules_dedup", RulesDedupSettings),
        "sample": sample_input("train"),
        "captures": AssetIn(
            key=_CAPTURE_KEY, dagster_type=_CAPTURE_INPUTS_TYPE, partition_mapping=AllPartitionMapping(),
            input_manager_key="rules_capture_inputs",
        ),
    },
)
def rules_dedup(
    context: AssetExecutionContext,
    settings: RulesDedupSettings,
    sample: RulesSample,
    captures: dict[str, RulesCaptureArtifact | None],
) -> Output[RulesDedupArtifact]:
    """Judge proposals from exactly the selected captures sharing one pinned learning lineage."""
    train_pin = require_sample(
        context.instance, sample, "train", settings.train_sources, settings.policy.sample,
        required_categories=settings.policy.categories,
    )
    train = sample.corpus
    policy = settings.policy
    selected: list[RulesCaptureArtifact] = []
    for category in policy.categories:
        if (capture := captures.get(category)) is None:
            raise IntegrityError(f"Missing or invalid selected capture partition: {category}")
        selected.append(capture)
    if any(
        item.category != category
        or item.sources_digest != settings.train_sources.category_digests.get(category)
        or item.result.corpus_digest != train_pin.digest
        or item.guide_sha256 != policy.guide_sha256
        or item.inference_digest != settings.agent.inference_digest
        or item.result.runtime_version != settings.runtime.version
        for category, item in zip(policy.categories, selected, strict=True)
    ):
        raise IntegrityError("Capture partitions disagree with the pinned train sample, sources, guide, runtime or model")
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    environment: Callable[[str], str] = context.resources.rules_model_environment
    with graph_log(context.log.info, environment):
        result = deduplicate_rules(
            _agent(context, settings.agent, policy.guide_sha256), train, client, tuple(item.result for item in selected)
        )
    if not result.complete:
        record_rules_evidence(context, result)
        raise IntegrityError("Dedup did not finalize every nominated batch")
    return Output(
        RulesDedupArtifact(pins=LearningPins(
            train=train_pin, categories=policy.categories, runtime_version=policy.runtime_version,
            guide_sha256=policy.guide_sha256, sample=policy.sample,
        ), result=result),
        metadata={
            "rules": len(result.packages), "judge batches": len(result.decisions), "Train digest": train_pin.digest,
            "Train rows": train_pin.row_count,
        },
    )


@asset(
    key=_FINAL_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "rules_finalize"},
    partitions_def=RULES_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={RULES_CONFIG_IO},
    dagster_type=_FINAL_TYPE,
    ins={
        "settings": mapped_input("rules_finalize", RulesFullFinalizeSettings),
        "train": _full_train_input(),
        "constructions": AssetIn(
            key=_CONSTRUCTION_KEY, dagster_type=_CONSTRUCTION_INPUTS_TYPE, partition_mapping=AllPartitionMapping(),
            input_manager_key="rules_construction_inputs",
        ),
    },
)
def rules_finalize(
    context: AssetExecutionContext,
    settings: RulesFullFinalizeSettings,
    train: Corpus,
    constructions: dict[str, Construction | None],
) -> Output[FinalizedRules]:
    """Verify candidates and the surviving bundle on the complete pinned train, then freeze it."""
    if (
        train.split != "train" or train.category_sources_digests != settings.train_sources.category_digests
        or train.digest != current_merge_digest(context.instance, "train")
    ):
        raise IntegrityError("Full train disagrees with the pinned training lineage")
    builds: list[Construction] = []
    for category in settings.policy.categories:
        if (build := constructions.get(category)) is None:
            raise IntegrityError(f"Missing or invalid construction partition: {category}")
        capture_record = current_configuration_record(context.instance, _PATTERNS_KEY, category)
        capture_materialization = capture_record.asset_materialization
        if (
            build.capture.category != category or build.capture.train_digest != train.digest
            or build.capture.train_rows != len(train.rows) or build.runtime_version != settings.runtime.version
            or build.capture.parser_version != settings.runtime.version or build.guide_sha256 != settings.policy.guide_sha256
            or build.authoring_sha256 != CONSTRUCTION_PROMPT_DIGEST
            or build.capture.guide_sha256 != PATTERN_GUIDE_DIGEST or build.capture.selection != settings.policy.sample
            or build.capture.inference_digest != settings.inference_digest
            or build.inference_digest != settings.inference_digest
            or build.capture_digest != sha256(build.capture.model_dump_json().encode()).hexdigest()
            or capture_materialization is None
            or capture_materialization.metadata.get("codebench/config_digest") != TextMetadataValue(build.capture_digest)
        ):
            raise IntegrityError(f"Construction disagrees with pinned train, guide, or runtime: {category}")
        require_frozen_train_source(
            context.instance, build.capture.seeds, settings.train_sources, settings.policy.categories,
        )
        builds.append(build)
    finalized = verify_rules(BashguardClient(settings.runtime.base_url, settings.runtime.version), train, tuple(builds))
    digest = record_rules_evidence(context, finalized.evidence)
    if not finalized.can_freeze:
        raise Failure(
            "Final bundle does not pass full train replay",
            metadata={
                RULES_EVIDENCE_DIGEST: digest, "Train input errors": len(finalized.evidence.input_errors),
                "Rules losing evidenced hits": len(finalized.evidence.missing_rule_ids),
                "Train rows": len(train.rows),
            },
        )
    bundle = freeze_learned_bundle(finalized.packages)
    receipt = finalized.evidence.combined
    pins = LearningPins(
        **settings.policy.model_dump(), train=SplitPin(digest=train.digest, row_count=len(train.rows)),
    )
    return Output(
        FinalizedRules(
            pins=pins, bundle=bundle, bundle_sha256=receipt.bundle_sha256, train_scope="full",
            training=TrainFingerprint.from_corpus(train, categories=pins.categories),
            train_sources_digest=sources_digest(settings.train_sources),
            pattern_guide_sha256=PATTERN_GUIDE_DIGEST, construction_prompt_sha256=CONSTRUCTION_PROMPT_DIGEST,
            finalization_policy_version=FINALIZATION_POLICY_VERSION,
        ),
        metadata={
            "rules": len(bundle.rules), "bundle digest": receipt.bundle_sha256, "Train digest": pins.train.digest,
            "Train rows": pins.train.row_count, RULES_EVIDENCE_DIGEST: digest,
            "Train input errors": len(finalized.evidence.input_errors),
            "Accepted requirements": sum(item.status == "accepted" for item in finalized.evidence.requirements),
            "Rejected requirements": sum(item.status == "rejected" for item in finalized.evidence.requirements),
            "Train exact": sum(row.passed for row in receipt.rows),
        },
    )


@asset(
    key=RULES_EVAL_KEY,
    group_name=RULES_GROUP,
    tags={"stage": "rules_eval"},
    partitions_def=RULES_PARTITIONS,
    io_manager_key=TRAIN_TABLE_IO,
    required_resource_keys={RULES_CONFIG_IO},
    dagster_type=RULES_METRICS_TYPE,
    deps=[_TRAIN_KEY],
    ins={
        "settings": mapped_input("rules_eval", RulesEvalSettings),
        "sample": sample_input("test"),
        "finalized": AssetIn(key=_FINAL_KEY, dagster_type=_FINAL_TYPE),
    },
)
def rules_eval(
    context: AssetExecutionContext,
    settings: RulesEvalSettings,
    sample: RulesSample,
    finalized: FinalizedRules,
) -> Output[DataFrame[RulesMetricsTable]]:
    """Evaluate a frozen bundle on held-out data without model calls or reading train rows."""
    if (
        not finalized.pins.matches(settings.policy) or finalized.training.digest != finalized.pins.train.digest
        or finalized.training.categories != finalized.pins.categories
    ):
        raise IntegrityError("Final bundle disagrees with the pinned learning lineage")
    test_pin = require_sample(context.instance, sample, "test", settings.test_sources, settings.policy.sample)
    if finalized.train_scope == "sample":
        train_source = require_frozen_train_source(
            context.instance, finalized.pins.train, settings.train_sources, settings.policy.categories,
        )
    else:
        if finalized.finalization_policy_version != FINALIZATION_POLICY_VERSION:
            raise IntegrityError("Frozen bundle uses an outdated finalization policy; rerun rules-finalize")
        train_source = current_merge_digest(context.instance, "train")
        if (
            finalized.pins.train.digest != train_source
            or finalized.train_sources_digest != sources_digest(settings.train_sources)
            or finalized.pattern_guide_sha256 != PATTERN_GUIDE_DIGEST
            or finalized.construction_prompt_sha256 != CONSTRUCTION_PROMPT_DIGEST
        ):
            raise IntegrityError("Frozen bundle does not match the current full train or authoring policy")
    if train_source == sample.source_digest or finalized.pins.train.digest == test_pin.digest:
        raise IntegrityError("Holdout evaluation requires distinct train and test snapshots")
    receipt = evaluate_corpus(
        BashguardClient(settings.runtime.base_url, settings.runtime.version), finalized.bundle, sample.corpus
    )
    if receipt.bundle_sha256 != finalized.bundle_sha256:
        raise IntegrityError("Scored bundle differs from the frozen training bundle")
    metrics = score_holdout(receipt, finalized.training)
    record_rules_evidence(context, receipt)
    return Output(
        aggregate_holdout(metrics),
        metadata={
            "Outcome distribution": MetadataValue.md(holdout_chart(metrics)),
            "Held-out support": metrics.overall.support,
            "Exact matches": metrics.overall.correct,
            "Wrong matches": metrics.overall.wrong,
            "Abstentions": metrics.overall.abstain,
            "Evaluator errors": metrics.overall.error,
            "Bundle digest": metrics.bundle_sha256,
            "Test digest": metrics.test_digest,
            "Test rows": test_pin.row_count,
            "Train digest": finalized.pins.train.digest,
            "Train rows": finalized.pins.train.row_count,
        },
    )


RULES_ASSETS: Final = (
    rules_train_sample, rules_test_sample, patterns_capture, rules_construction,
    rules_capture, rules_dedup, rules_finalize, rules_eval, rules_eval_report,
)
RULES_JOB_SELECTIONS: Final = {
    "sample_rules_train": AssetSelection.assets(mapping_key(sample_scope("train")), rules_train_sample),
    "sample_rules_test": AssetSelection.assets(mapping_key(sample_scope("test")), rules_test_sample),
    "capture_rules": AssetSelection.assets(mapping_key("rules_capture"), rules_capture),
    "capture_patterns": AssetSelection.assets(mapping_key("patterns_capture"), patterns_capture),
    "construct_rules": AssetSelection.assets(mapping_key("rules_construction"), rules_construction),
    "deduplicate_rules_sample": AssetSelection.assets(mapping_key("rules_dedup"), rules_dedup),
    "learn_rules": AssetSelection.assets(mapping_key("rules_finalize"), rules_finalize),
    "evaluate_rules": AssetSelection.assets(mapping_key("rules_eval"), rules_eval, rules_eval_report),
}
