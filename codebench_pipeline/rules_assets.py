from collections.abc import Callable
from hashlib import sha256
from typing import Final

from dagster import (
    AllPartitionMapping,
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    AssetSelection,
    DataVersion,
    Failure,
    MetadataValue,
    Output,
    PythonObjectDagsterType,
    SpecificPartitionsPartitionMapping,
    asset,
)
from pandera.typing import DataFrame

from codebench_pipeline.agent_trace import graph_log
from codebench_pipeline.config_assets import (
    mapped_input,
    mapping_key,
    mapping_type,
)
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.rules_agents import RuleAgent
from codebench_pipeline.rules_artifacts import (
    RULES_EVAL_KEY,
    RULES_EVIDENCE_DIGEST,
    RULES_METRICS_TYPE,
    FinalizedRules,
    RulesMetricsTable,
    aggregate_holdout,
    holdout_chart,
    record_rules_evidence,
)
from codebench_pipeline.rules_capture_grounding import CaptureGrounding
from codebench_pipeline.rules_checkpoint import (
    rules_checkpoint_eval,
    rules_checkpoint_report,
    rules_checkpoint_train,
)
from codebench_pipeline.rules_construction import CONSTRUCTION_PROMPT_DIGEST, Construction, construct_rules
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import BashguardClient, evaluate_corpus, freeze_learned_bundle
from codebench_pipeline.rules_finalization import (
    FINALIZATION_POLICY_VERSION,
    ConstructionDedup,
    deduplicate_constructions,
    verify_rules,
)
from codebench_pipeline.rules_metrics import TrainFingerprint, score_holdout
from codebench_pipeline.rules_patterns import PATTERN_GUIDE_DIGEST, PatternCapture, capture_patterns
from codebench_pipeline.rules_registration_config import SplitPin
from codebench_pipeline.rules_report_asset import rules_eval_report
from codebench_pipeline.rules_report_examples import report_evidence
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
    RULES_CONSTRUCTION_GROUP,
    RULES_EVALUATION_GROUP,
    RULES_FINALIZATION_GROUP,
    RULES_PARTITIONS,
    RULES_PATTERNS_GROUP,
    AgentSettings,
    LearningPins,
    RulesConstructionSettings,
    RulesEvalSettings,
    RulesFullFinalizeSettings,
    RulesPatternSettings,
)
from codebench_pipeline.storage import IntegrityError, fingerprint
from codebench_pipeline.train_assets import TRAIN_TABLE_IO

_DEDUP_KEY: Final = AssetKey(["codebench", "rules_dedup"])
_FINAL_KEY: Final = AssetKey(["codebench", "rules_finalize"])
_PATTERNS_KEY: Final = AssetKey(["codebench", "patterns_capture"])
_CONSTRUCTION_KEY: Final = AssetKey(["codebench", "rules_construction"])
_TRAIN_KEY: Final = AssetKey(["train", "merged_rows"])
_PATTERNS_TYPE: Final = mapping_type(PatternCapture)
_PATTERN_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesPatternInputs")
_CONSTRUCTION_TYPE: Final = mapping_type(Construction)
_CONSTRUCTION_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesConstructionInputs")
_DEDUP_TYPE: Final = mapping_type(ConstructionDedup)
_FINAL_TYPE: Final = PythonObjectDagsterType(FinalizedRules, name="FinalizedRules")


def _agent(
    context: AssetExecutionContext, settings: AgentSettings, guide_sha256: str, *, pattern_capture: bool = False,
) -> RuleAgent:
    credential: Callable[[str], str] = context.resources.rules_model_environment
    key = settings.model.api_key_env
    return RuleAgent(
        model=settings.model,
        backend_revision=settings.backend_revision,
        guide=settings.guide,
        guide_sha256=guide_sha256,
        max_request_bytes=settings.max_request_bytes,
        pattern_capture=pattern_capture,
        api_key=credential(key) if key is not None else None,
    )


def _full_train_input(*, category_partitioned: bool = False) -> AssetIn:
    return AssetIn(
        key=_TRAIN_KEY, dagster_type=mapping_type(Corpus), input_manager_key="rules_corpus_input",
        partition_mapping=SpecificPartitionsPartitionMapping([CODEBENCH_DATASET_ID]) if category_partitioned else None,
    )


@asset(
    key=_PATTERNS_KEY,
    group_name=RULES_PATTERNS_GROUP,
    tags={"stage": "patterns_capture"},
    partitions_def=CAPTURE_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={"rules_model_environment", "labeling_runtime", RULES_CONFIG_IO},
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
    grounding = None
    if settings.documentation is not None:
        runtime: LabelingRuntime = context.resources.labeling_runtime
        grounding = CaptureGrounding(settings.documentation, GroundingCredentials.bind(
            settings.documentation, runtime.credential, keenable_ledger=runtime.keenable_admission,
        ))
    with graph_log(context.log.info, environment):
        result = capture_patterns(
            train, sample, settings.category, client,
            _agent(context, settings.agent, PATTERN_GUIDE_DIGEST, pattern_capture=True),
            settings.agent.inference_digest, settings.batching, grounding=grounding,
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
    group_name=RULES_CONSTRUCTION_GROUP,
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
        or not capture.uses_command_similarity(settings.command_similarity)
    ):
        raise IntegrityError("Requirements disagree with the category, parser, current train or seed selection")
    environment: Callable[[str], str] = context.resources.rules_model_environment
    with graph_log(context.log.info, environment):
        result = construct_rules(
            capture, sha256(capture.model_dump_json().encode()).hexdigest(),
            BashguardClient(settings.runtime.base_url, settings.runtime.version),
            _agent(context, settings.agent, settings.guide_sha256), settings.agent.inference_digest,
            settings.snippet_library,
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


def _construction_input() -> AssetIn:
    return AssetIn(
        key=_CONSTRUCTION_KEY, dagster_type=_CONSTRUCTION_INPUTS_TYPE, partition_mapping=AllPartitionMapping(),
        input_manager_key="rules_construction_inputs",
    )


def _selected_constructions(
    settings: RulesFullFinalizeSettings, constructions: dict[str, Construction | None],
) -> tuple[Construction, ...]:
    selected: list[Construction] = []
    for category in settings.policy.categories:
        if (build := constructions.get(category)) is None or build.capture.category != category:
            raise IntegrityError(f"Missing or invalid construction partition: {category}")
        selected.append(build)
    return tuple(selected)


@asset(
    key=_DEDUP_KEY,
    group_name=RULES_FINALIZATION_GROUP,
    tags={"stage": "rules_dedup"},
    partitions_def=RULES_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    dagster_type=_DEDUP_TYPE,
    ins={
        "settings": mapped_input("rules_finalize", RulesFullFinalizeSettings),
        "constructions": _construction_input(),
    },
)
def rules_dedup(
    settings: RulesFullFinalizeSettings, constructions: dict[str, Construction | None],
) -> Output[ConstructionDedup]:
    """Identify exact duplicate packages without discarding their requirement lineage."""
    result = deduplicate_constructions(_selected_constructions(settings, constructions))
    unique = len(set(result.signatures.values()))
    return Output(
        result,
        data_version=DataVersion(fingerprint(result.model_dump_json())),
        metadata={
            "Candidate rules": len(result.signatures),
            "Distinct packages": unique,
            "Exact duplicates": len(result.signatures) - unique,
        },
    )


@asset(
    key=_FINAL_KEY,
    group_name=RULES_FINALIZATION_GROUP,
    tags={"stage": "rules_finalize"},
    partitions_def=RULES_PARTITIONS,
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={RULES_CONFIG_IO},
    dagster_type=_FINAL_TYPE,
    ins={
        "settings": mapped_input("rules_finalize", RulesFullFinalizeSettings),
        "train": _full_train_input(),
        "patterns": AssetIn(
            key=_PATTERNS_KEY, dagster_type=_PATTERN_INPUTS_TYPE, partition_mapping=AllPartitionMapping(),
            input_manager_key="rules_pattern_inputs",
        ),
        "constructions": _construction_input(),
        "dedup": AssetIn(key=_DEDUP_KEY, dagster_type=_DEDUP_TYPE),
    },
)
def rules_finalize(
    context: AssetExecutionContext,
    settings: RulesFullFinalizeSettings,
    train: Corpus,
    patterns: dict[str, PatternCapture | None],
    constructions: dict[str, Construction | None],
    dedup: ConstructionDedup,
) -> Output[FinalizedRules]:
    """Verify candidates and the surviving bundle on the complete pinned train, then freeze it."""
    if (
        train.split != "train" or train.category_sources_digests != settings.train_sources.category_digests
        or train.digest != current_merge_digest(context.instance, "train")
    ):
        raise IntegrityError("Full train disagrees with the pinned training lineage")
    builds = _selected_constructions(settings, constructions)
    for build in builds:
        category = build.capture.category
        capture = patterns.get(category)
        if capture is None or capture != build.capture:
            raise IntegrityError(f"Construction disagrees with the persisted pattern capture: {category}")
        if (
            build.capture.train_digest != train.digest
            or build.capture.train_rows != len(train.rows) or build.runtime_version != settings.runtime.version
            or build.capture.parser_version != settings.runtime.version or build.guide_sha256 != settings.policy.guide_sha256
            or build.authoring_sha256 != CONSTRUCTION_PROMPT_DIGEST
            or build.snippet_library_sha256 != settings.policy.snippet_library_sha256
            or build.capture.guide_sha256 != PATTERN_GUIDE_DIGEST or build.capture.selection != settings.policy.sample
            or not build.capture.uses_command_similarity(settings.policy.command_similarity)
            or build.capture.inference_digest != (settings.pattern_inference_digest or settings.inference_digest)
            or build.inference_digest != settings.inference_digest
            or build.capture_digest != sha256(build.capture.model_dump_json().encode()).hexdigest()
        ):
            raise IntegrityError(f"Construction disagrees with pinned train, guide, or runtime: {category}")
        require_frozen_train_source(
            context.instance, build.capture.seeds, settings.train_sources, settings.policy.categories,
        )
    finalized = verify_rules(BashguardClient(settings.runtime.base_url, settings.runtime.version), train, builds, dedup,
                             non_deny_controls=settings.non_deny_controls)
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
    group_name=RULES_EVALUATION_GROUP,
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
    table = aggregate_holdout(metrics)
    table.attrs["test_evidence"] = report_evidence(receipt, finalized.bundle).model_dump(mode="json")
    return Output(
        table,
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
    rules_dedup, rules_finalize, rules_eval, rules_eval_report,
    rules_checkpoint_train, rules_checkpoint_eval, rules_checkpoint_report,
)
RULES_JOB_SELECTIONS: Final = {
    "sample_rules_train": AssetSelection.assets(mapping_key(sample_scope("train")), rules_train_sample),
    "sample_rules_test": AssetSelection.assets(mapping_key(sample_scope("test")), rules_test_sample),
    "capture_patterns": AssetSelection.assets(mapping_key("patterns_capture"), patterns_capture),
    "construct_rules": AssetSelection.assets(mapping_key("rules_construction"), rules_construction),
    "learn_rules": AssetSelection.assets(mapping_key("rules_finalize"), rules_dedup, rules_finalize),
    "evaluate_rules": AssetSelection.assets(mapping_key("rules_eval"), rules_eval, rules_eval_report),
    "replay_rules_checkpoint": AssetSelection.assets(
        mapping_key("rules_eval"), rules_checkpoint_train, rules_checkpoint_eval, rules_checkpoint_report,
    ),
}
