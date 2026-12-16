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
    Output,
    PythonObjectDagsterType,
    ResourceParam,
    asset,
)
from dagster import Optional as DagsterOptional
from pandera.typing import DataFrame

from codebench_pipeline.agent_trace import graph_log
from codebench_pipeline.config_assets import (
    ConfigRunIOManager,
    current_configuration_record,
    mapped_input,
    mapping_key,
    mapping_type,
)
from codebench_pipeline.git_publication_config import RulesPublicationSettings
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.rules_agents import RuleAgent
from codebench_pipeline.rules_artifacts import (
    RULES_EVAL_KEY,
    RULES_EVIDENCE_DIGEST,
    RULES_METRICS_TYPE,
    FinalizedRules,
    RulesMetricsTable,
    aggregate_metrics,
    record_rules_evidence,
)
from codebench_pipeline.rules_capture_grounding import CaptureGrounding
from codebench_pipeline.rules_construction import CONSTRUCTION_PROMPT_DIGEST, Construction, construct_rules
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import (
    BashguardClient,
    bundle_fixture_failures,
    evaluate_corpus,
    evaluate_package,
    freeze_learned_bundle,
)
from codebench_pipeline.rules_finalization import (
    FINALIZATION_POLICY_VERSION,
    ConstructionDedup,
    deduplicate_constructions,
    verify_rules,
)
from codebench_pipeline.rules_grader import GRADER_DIGEST, GRADER_POLICY
from codebench_pipeline.rules_metrics import score_test
from codebench_pipeline.rules_patterns import PATTERN_GUIDE_DIGEST, PatternCapture, capture_patterns
from codebench_pipeline.rules_registration_config import SplitPin
from codebench_pipeline.rules_release_import import RulesReleaseConfig, RulesReleaseImports
from codebench_pipeline.rules_report_asset import rules_eval_report
from codebench_pipeline.rules_report_examples import report_evidence
from codebench_pipeline.rules_sample_assets import (
    current_merge_digest,
    require_frozen_test_source,
    require_sample,
    rules_test_sample,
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
_TEST_KEY: Final = AssetKey(["test", "merged_rows"])
_PATTERNS_TYPE: Final = mapping_type(PatternCapture)
_PATTERN_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesPatternInputs")
_CONSTRUCTION_TYPE: Final = mapping_type(Construction)
_CONSTRUCTION_INPUTS_TYPE: Final = PythonObjectDagsterType(dict, name="RulesConstructionInputs")
_DEDUP_TYPE: Final = mapping_type(ConstructionDedup)
_FINAL_TYPE: Final = mapping_type(FinalizedRules)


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


def _full_test_input() -> AssetIn:
    return AssetIn(
        key=_TEST_KEY, dagster_type=mapping_type(Corpus), input_manager_key="rules_corpus_input",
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
        "sample": sample_input("test"),
        "test": _full_test_input(),
    },
)
def patterns_capture(
    context: AssetExecutionContext, settings: RulesPatternSettings, sample: RulesSample, test: Corpus,
) -> Output[PatternCapture]:
    """Discover requirements from seeds and independently search the complete merged test."""
    require_sample(
        context.instance, sample, "test", settings.test_sample.sources, settings.test_sample.selection,
        required_categories=settings.test_sample.required_categories,
    )
    if test.split != "test" or test.digest != sample.source_digest:
        raise IntegrityError("Capture seeds and full test must identify the same snapshot")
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
            test, sample, settings.category, client,
            _agent(context, settings.agent, PATTERN_GUIDE_DIGEST, pattern_capture=True),
            settings.agent.inference_digest, settings.batching, grounding=grounding,
        )
    if any(run.status != "finished" for run in result.runs):
        digest = record_rules_evidence(context, result)
        raise Failure("Pattern capture did not complete all seed groups", metadata={RULES_EVIDENCE_DIGEST: digest})
    return Output(result, data_version=DataVersion(fingerprint(result.model_dump_json())), metadata={
        "requirements": len(result.requirements),
        "verified requirements": sum(req.receipt.status == "verified" for req in result.requirements),
        "Test rows": result.test_rows,
        "Test digest": result.test_digest,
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
        "test": _full_test_input(),
    },
)
def rules_construction(
    context: AssetExecutionContext, settings: RulesConstructionSettings, capture: PatternCapture, test: Corpus,
) -> Output[Construction]:
    """Author and preview rule packages for verified requirements using their masked witnesses."""
    if (
        settings.category != context.partition_key or settings.category != capture.category
        or capture.parser_version != settings.runtime.version
        or capture.guide_sha256 != PATTERN_GUIDE_DIGEST
        or capture.test_digest != current_merge_digest(context.instance, "test")
        or not capture.uses_command_similarity(settings.command_similarity)
    ):
        raise IntegrityError("Requirements disagree with the category, parser, current test or seed selection")
    environment: Callable[[str], str] = context.resources.rules_model_environment
    with graph_log(context.log.info, environment):
        result = construct_rules(
            capture, sha256(capture.model_dump_json().encode()).hexdigest(),
            BashguardClient(settings.runtime.base_url, settings.runtime.version),
            _agent(context, settings.agent, settings.guide_sha256), settings.agent.inference_digest,
            test, settings.snippet_library,
        )
    if any(decision.run.status != "finished" or decision.finish is None for decision in result.decisions):
        digest = record_rules_evidence(context, result)
        raise Failure("Rule construction could not reach a decision", metadata={RULES_EVIDENCE_DIGEST: digest})
    return Output(result, data_version=DataVersion(fingerprint(result.model_dump_json())), metadata={
        "requirements": len(result.decisions),
        "implemented requirements": sum(bool(decision.candidates) for decision in result.decisions),
        "candidate rules": sum(len(decision.candidates) for decision in result.decisions),
        "Test digest": capture.test_digest,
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
    io_manager_key=RULES_CONFIG_IO,
    required_resource_keys={RULES_CONFIG_IO, "rules_model_environment"},
    dagster_type=_FINAL_TYPE,
    ins={
        "settings": mapped_input("rules_finalize", RulesFullFinalizeSettings),
        "test": _full_test_input(),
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
    test: Corpus,
    patterns: dict[str, PatternCapture | None],
    constructions: dict[str, Construction | None],
    dedup: ConstructionDedup,
) -> Output[FinalizedRules]:
    """Verify candidates and the surviving bundle on the complete pinned test, then freeze it."""
    if (
        test.split != "test" or test.category_sources_digests != settings.test_sources.category_digests
        or test.digest != current_merge_digest(context.instance, "test")
    ):
        raise IntegrityError("Full test disagrees with the pinned test lineage")
    builds = _selected_constructions(settings, constructions)
    for build in builds:
        category = build.capture.category
        capture = patterns.get(category)
        if capture is None or capture != build.capture:
            raise IntegrityError(f"Construction disagrees with the persisted pattern capture: {category}")
        if (
            build.capture.test_digest != test.digest
            or build.capture.test_rows != len(test.rows) or build.runtime_version != settings.runtime.version
            or build.capture.parser_version != settings.runtime.version or build.guide_sha256 != settings.policy.guide_sha256
            or build.authoring_sha256 != CONSTRUCTION_PROMPT_DIGEST
            or build.snippet_library_sha256 != settings.policy.snippet_library_sha256
            or build.capture.guide_sha256 != PATTERN_GUIDE_DIGEST or build.capture.selection != settings.policy.sample
            or not build.capture.uses_command_similarity(settings.policy.command_similarity)
            or build.capture.inference_digest != (settings.pattern_inference_digest or settings.inference_digest)
            or build.inference_digest != settings.inference_digest
            or build.capture_digest != sha256(build.capture.model_dump_json().encode()).hexdigest()
        ):
            raise IntegrityError(f"Construction disagrees with pinned test, guide, or runtime: {category}")
        require_frozen_test_source(
            context.instance, build.capture.seeds, settings.test_sources, settings.policy.categories,
        )
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    grader = _agent(context, settings.grader, GRADER_DIGEST)
    with graph_log(context.log.info, context.resources.rules_model_environment):
        final = verify_rules(
            client, test, builds, dedup, grader=grader, non_deny_controls=settings.non_deny_controls,
        )
    digest = record_rules_evidence(context, final.evidence)
    if not final.can_freeze:
        raise Failure("Final bundle does not pass full test replay or grading", metadata={RULES_EVIDENCE_DIGEST: digest})
    bundle = freeze_learned_bundle(final.packages)
    selected = {rule.id for rule in bundle.rules}
    checks = [check for requirement in final.evidence.requirements for check in requirement.checks]
    result = FinalizedRules(
        pins=LearningPins(**settings.policy.model_dump(), test=SplitPin(digest=test.digest, row_count=len(test.rows))),
        bundle=bundle, bundle_sha256=final.evidence.combined.bundle_sha256,
        replay_digest=sha256(final.evidence.combined.model_dump_json().encode()).hexdigest(),
        packages=final.packages, rejected_inputs=final.evidence.rejected_inputs,
        reviews={c.rule_id: c.review for c in checks if c.rule_id in selected and c.review is not None},
        test_sources_digest=sources_digest(settings.test_sources), pattern_guide_sha256=PATTERN_GUIDE_DIGEST,
        construction_prompt_sha256=CONSTRUCTION_PROMPT_DIGEST, grader_policy_sha256=GRADER_POLICY,
        grader_inference_digest=settings.grader.inference_digest,
        finalization_policy_version=FINALIZATION_POLICY_VERSION,
    )
    return Output(result, data_version=DataVersion(fingerprint(result.model_dump_json())), metadata={
        "rules": len(bundle.rules), "bundle digest": result.bundle_sha256, "Test digest": test.digest,
        "Test rows": len(test.rows), "Test input errors": len(result.rejected_inputs),
        "Rejected candidates": sum(c.diagnostic is not None for c in checks),
        "Deferred by bundle limits": len(final.evidence.deferred_rule_ids),
        "Regression cases": sum(len(p.tests) for p in result.packages),
        "Test exact": sum(row.passed for row in final.evidence.combined.rows), RULES_EVIDENCE_DIGEST: digest,
    })


def _check_pins(
    context: AssetExecutionContext, settings: RulesEvalSettings, test: Corpus, finalized: FinalizedRules,
) -> None:
    _check_release_lineage(context, settings, test, finalized)
    if not finalized.pins.matches(settings.policy) or finalized.grader_inference_digest != settings.grader_inference_digest:
        raise IntegrityError("Final bundle disagrees with the pinned learning lineage")


def _check_release_lineage(
    context: AssetExecutionContext, settings: RulesEvalSettings, test: Corpus, finalized: FinalizedRules,
) -> None:
    if finalized.finalization_policy_version != FINALIZATION_POLICY_VERSION:
        raise IntegrityError("Frozen bundle uses an outdated finalization policy; rerun rules-finalize")
    if (
        test.split != "test"
        or test.digest != current_merge_digest(context.instance, "test")
        or finalized.pins.test != SplitPin(digest=test.digest, row_count=len(test.rows))
        or test.category_sources_digests != settings.test_sources.category_digests
        or finalized.test_sources_digest != sources_digest(settings.test_sources)
        or finalized.pattern_guide_sha256 != PATTERN_GUIDE_DIGEST
        or finalized.construction_prompt_sha256 != CONSTRUCTION_PROMPT_DIGEST
        or finalized.grader_policy_sha256 != GRADER_POLICY
        or finalized.pins.guide_sha256 != settings.policy.guide_sha256
        or finalized.pins.snippet_library_sha256 != settings.policy.snippet_library_sha256
        or finalized.pins.non_deny_controls_sha256 != settings.policy.non_deny_controls_sha256
    ):
        raise IntegrityError("Final bundle disagrees with the pinned learning lineage")


def _eval_inputs() -> dict[str, AssetIn]:
    return {
        "settings": mapped_input("rules_eval", RulesEvalSettings),
        "test": _full_test_input(),
        "finalized": AssetIn(key=_FINAL_KEY, dagster_type=_FINAL_TYPE),
    }


@asset(
    key=RULES_EVAL_KEY, group_name=RULES_EVALUATION_GROUP, tags={"stage": "rules_eval"},
    io_manager_key=TRAIN_TABLE_IO, required_resource_keys={RULES_CONFIG_IO}, dagster_type=RULES_METRICS_TYPE,
    ins=_eval_inputs(),
)
def rules_eval(
    context: AssetExecutionContext, settings: RulesEvalSettings, test: Corpus, finalized: FinalizedRules,
) -> Output[DataFrame[RulesMetricsTable]]:
    """Measure exact four-field predictions on every test row, including errors in the denominator."""
    _check_pins(context, settings, test, finalized)
    receipt = evaluate_corpus(BashguardClient(settings.runtime.base_url, settings.runtime.version), finalized.bundle, test)
    if receipt.bundle_sha256 != finalized.bundle_sha256:
        raise IntegrityError("Scored bundle differs from the frozen bundle")
    replay_digest = record_rules_evidence(context, receipt)
    metrics = score_test(receipt)
    table = aggregate_metrics(metrics)
    table.attrs["test_evidence"] = report_evidence(receipt, finalized.bundle).model_dump(mode="json")
    table.attrs["finalization_digest"] = fingerprint(finalized.model_dump_json())
    table.attrs["replay_digest"] = replay_digest
    return Output(table, metadata={
        "Exact matches": metrics.overall.correct, "Wrong matches": metrics.overall.wrong,
        "Abstentions": metrics.overall.abstain, "Evaluator errors": metrics.overall.error,
        "Bundle digest": metrics.bundle_sha256, "Test digest": metrics.test_digest,
        "Test rows": metrics.overall.support, "Coverage": metrics.overall.coverage,
    })


@asset(
    key=AssetKey(["codebench", "rules_release"]), group_name=RULES_EVALUATION_GROUP,
    tags={"stage": "rules_release"}, io_manager_key=RULES_CONFIG_IO, dagster_type=_FINAL_TYPE,
    deps=[_FINAL_KEY],
    ins={
        "settings": mapped_input("rules_eval", RulesEvalSettings),
        "test": _full_test_input(),
        "metrics": AssetIn(
            key=RULES_EVAL_KEY, dagster_type=DagsterOptional[RULES_METRICS_TYPE],
            input_manager_key="release_metrics_input",
        ),
        "publication": mapped_input("rules_publish", RulesPublicationSettings),
    },
)
def rules_release(
    context: AssetExecutionContext, config: RulesReleaseConfig,
    settings: RulesEvalSettings, test: Corpus, publication: RulesPublicationSettings,
    metrics: DataFrame[RulesMetricsTable] | None,
    rules_release_imports: ResourceParam[RulesReleaseImports],
    config_run_io_manager: ResourceParam[ConfigRunIOManager],
) -> Output[FinalizedRules]:
    """Release locally finalized or explicitly imported reviewed packages after a fresh replay."""
    if config.artifact_sha256 is not None and config.evaluator_sha256 is not None:
        imported = rules_release_imports.load(config.artifact_sha256)
        _check_release_lineage(context, settings, test, imported)
        with rules_release_imports.evaluator(config.evaluator_sha256) as client:
            return _verify_release(context, test, imported, publication, client, artifact_sha256=config.artifact_sha256)
    if config.artifact_sha256 is not None or config.evaluator_sha256 is not None:
        raise IntegrityError("Rules release import requires both the artifact and evaluator SHA-256")
    finalized_record = current_configuration_record(context.instance, _FINAL_KEY, None)
    finalized = config_run_io_manager.materialized_scope(finalized_record, FinalizedRules)
    _check_pins(context, settings, test, finalized)
    if metrics is None or metrics.attrs.get("finalization_digest") != fingerprint(finalized.model_dump_json()):
        raise IntegrityError("Evaluate this exact finalization before release")
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    return _verify_release(context, test, finalized, publication, client, metrics=metrics)


def _verify_release(
    context: AssetExecutionContext, test: Corpus, finalized: FinalizedRules, publication: RulesPublicationSettings,
    client: BashguardClient, *, metrics: DataFrame[RulesMetricsTable] | None = None, artifact_sha256: str | None = None,
) -> Output[FinalizedRules]:
    receipt = evaluate_corpus(client, finalized.bundle, test)
    score = score_test(receipt)
    # A portable release preserves its original receipt and records its actual new evaluator separately.
    comparable = receipt.model_copy(update={"runtime_version": finalized.pins.runtime_version})
    if (
        receipt.bundle_sha256 != finalized.bundle_sha256
        or (metrics is not None and (
            not metrics.equals(aggregate_metrics(score)) or metrics.attrs.get("replay_digest") != finalized.replay_digest
        ))
        or sha256(comparable.model_dump_json().encode()).hexdigest() != finalized.replay_digest
        or receipt.replay_errors(finalized.rejected_inputs)
    ):
        raise Failure("Release requires unchanged full-test metrics and replay receipts")
    try:
        publication.gate.require(
            correct=score.overall.correct, wrong=score.overall.wrong, errors=score.overall.error, total=len(test.rows),
        )
    except IntegrityError as error:
        raise Failure(str(error)) from error
    for package, hits in zip(finalized.packages, receipt.hit_sets, strict=True):
        single = evaluate_package(client, package, test)
        if (
            not single.fixtures_passed or single.replay_errors(finalized.rejected_inputs)
            or not hits.row_ids or single.hit_sets != (hits,)
            or any(row.rule_ids and not row.passed for row in single.rows)
        ):
            raise Failure(f"Release regression: {package.rule.id}")
    if failures := bundle_fixture_failures(client, finalized.packages):
        raise Failure("Release regression in combined rule suite", metadata={"failing suites": len(failures)})
    if current_merge_digest(context.instance, "test") != test.digest:
        raise IntegrityError("The test merge changed during rules release verification")
    if artifact_sha256 is not None:
        context.add_output_metadata({
            "Imported artifact SHA-256": artifact_sha256,
            "Replay evaluator": client.runtime_version,
            RULES_EVIDENCE_DIGEST: record_rules_evidence(context, receipt),
        })
    return Output(finalized, data_version=DataVersion(fingerprint(finalized.model_dump_json())), metadata={
        "rules": len(finalized.packages), "bundle digest": finalized.bundle_sha256, "Test digest": test.digest,
        "Test rows": len(test.rows), "Exact matches": score.overall.correct, "Wrong matches": score.overall.wrong,
        "Evaluator errors": score.overall.error,
        "Regression cases": sum(len(p.tests) for p in finalized.packages),
    })


RULES_ASSETS: Final = (
    rules_test_sample, patterns_capture, rules_construction, rules_dedup, rules_finalize,
    rules_eval, rules_eval_report, rules_release,
)
RULES_JOB_SELECTIONS: Final = {
    "sample_rules_test": AssetSelection.assets(mapping_key(sample_scope("test")), rules_test_sample),
    "capture_patterns": AssetSelection.assets(mapping_key("patterns_capture"), patterns_capture),
    "construct_rules": AssetSelection.assets(mapping_key("rules_construction"), rules_construction),
    "learn_rules": AssetSelection.assets(mapping_key("rules_finalize"), rules_dedup, rules_finalize),
    "evaluate_rules": AssetSelection.assets(mapping_key("rules_eval"), rules_eval, rules_eval_report),
    "release_rules": AssetSelection.assets(
        mapping_key("rules_eval"), ["datasets", "rules_publication_policy"], mapping_key("rules_publish"), rules_release,
    ),
}
