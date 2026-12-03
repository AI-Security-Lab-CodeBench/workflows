from typing import Final, Self

from dagster import (
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    AssetsDefinition,
    DataVersion,
    DynamicPartitionsDefinition,
    Output,
    SpecificPartitionsPartitionMapping,
    StaticPartitionsDefinition,
    asset,
)
from pydantic import Field, model_validator

from codebench_pipeline.command_similarity import DEFAULT_COMMAND_SIMILARITY, CommandSimilarity
from codebench_pipeline.config_assets import (
    GLOBAL_CONFIG,
    REGISTERED_CONFIG_TYPE,
    RegisteredConfig,
    mapping_key,
    mapping_type,
)
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.grounding_tools import LiveGroundingConfig
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.models import Digest
from codebench_pipeline.rules_contracts import Category
from codebench_pipeline.rules_patterns import PATTERN_GUIDE
from codebench_pipeline.rules_registration_config import (
    DEFAULT_PATTERN_BATCHING,
    DEFAULT_SAMPLE,
    NonDenyControls,
    PatternBatching,
    RegisteredRules,
    RulesPolicy,
    RulesRuntime,
    SampleSelection,
    SplitPin,
    non_deny_controls_digest,
)
from codebench_pipeline.rules_snippets import SnippetLibrary
from codebench_pipeline.storage import IntegrityError, fingerprint
from codebench_pipeline.train_config import MergeSettings, TrainConfig
from codebench_pipeline.typed_config import ConfigArtifact

RULES_REGISTRATION: Final = AssetKey(["codebench", "rules_registration"])
RULES_PARTITIONS: Final = StaticPartitionsDefinition([CODEBENCH_DATASET_ID])
CAPTURE_PARTITIONS: Final = DynamicPartitionsDefinition(name=f"{CODEBENCH_DATASET_ID}_train_categories")
RULES_CONFIG_IO: Final = "config_run_io_manager"
RULES_SAMPLING_GROUP: Final = "rules/sampling"
RULES_PATTERNS_GROUP: Final = "rules/patterns"
RULES_CONSTRUCTION_GROUP: Final = "rules/construction"
RULES_FINALIZATION_GROUP: Final = "rules/finalization"
RULES_EVALUATION_GROUP: Final = "rules/evaluation"


class LearningPolicy(ConfigArtifact):
    categories: tuple[Category, ...]
    runtime_version: str
    guide_sha256: Digest
    snippet_library_sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    non_deny_controls_sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    sample: SampleSelection = DEFAULT_SAMPLE
    command_similarity: CommandSimilarity = Field(
        default=DEFAULT_COMMAND_SIMILARITY, exclude_if=lambda value: value == DEFAULT_COMMAND_SIMILARITY
    )

    @classmethod
    def project(cls, registration: RulesPolicy) -> "LearningPolicy":
        return cls(
            categories=tuple(sorted(registration.categories)),
            runtime_version=registration.runtime.version,
            guide_sha256=registration.prompt_guide.sha256,
            snippet_library_sha256=registration.snippet_library_sha256,
            non_deny_controls_sha256=non_deny_controls_digest(registration.non_deny_controls),
            sample=registration.sample,
            command_similarity=registration.pattern_batching.command_similarity,
        )


class LearningPins(LearningPolicy):
    train: SplitPin

    def matches(self, policy: LearningPolicy) -> bool:
        return (
            self.categories == policy.categories and self.runtime_version == policy.runtime_version
            and self.guide_sha256 == policy.guide_sha256 and self.sample == policy.sample
            and self.command_similarity == policy.command_similarity
            and self.snippet_library_sha256 == policy.snippet_library_sha256
            and self.non_deny_controls_sha256 == policy.non_deny_controls_sha256
        )


class RulesSampleSettings(ConfigArtifact):
    selection: SampleSelection
    sources: MergeSettings
    required_categories: tuple[Category, ...] = ()


class AgentSettings(ConfigArtifact):
    model: ModelConfig
    backend_revision: str
    max_request_bytes: int
    guide: str

    @property
    def inference_digest(self) -> str:
        return fingerprint(self.model_dump_json(exclude={"guide"}))


class RulesCaptureSettings(ConfigArtifact):
    category: Category
    sources_digest: Digest
    train_sample: RulesSampleSettings
    guide_sha256: Digest
    runtime: RulesRuntime
    agent: AgentSettings
    grounding: LiveGroundingConfig


class RulesPatternSettings(ConfigArtifact):
    category: Category
    train_sample: RulesSampleSettings
    runtime: RulesRuntime
    agent: AgentSettings
    batching: PatternBatching = DEFAULT_PATTERN_BATCHING
    documentation: LiveGroundingConfig | None = Field(default=None, exclude_if=lambda value: value is None)


class RulesConstructionSettings(ConfigArtifact):
    category: Category
    runtime: RulesRuntime
    guide_sha256: Digest
    agent: AgentSettings
    command_similarity: CommandSimilarity = DEFAULT_COMMAND_SIMILARITY
    snippet_library: SnippetLibrary | None = Field(default=None, exclude_if=lambda value: value is None)


class RulesFinalizeSettings(ConfigArtifact):
    policy: LearningPolicy
    train_sources: MergeSettings
    runtime: RulesRuntime


class RulesDedupSettings(RulesFinalizeSettings):
    agent: AgentSettings


class RulesFullFinalizeSettings(RulesFinalizeSettings):
    non_deny_controls: NonDenyControls = Field(default=(), exclude_if=lambda value: not value)
    inference_digest: Digest
    pattern_inference_digest: Digest | None = None

    @model_validator(mode="after")
    def require_control_pin(self) -> Self:
        if non_deny_controls_digest(self.non_deny_controls) != self.policy.non_deny_controls_sha256:
            raise IntegrityError("Finalization controls disagree with their registered digest")
        return self


class RulesEvalSettings(ConfigArtifact):
    policy: LearningPolicy
    train_sources: MergeSettings
    test_sources: MergeSettings
    runtime: RulesRuntime


def _approved(config: RegisteredConfig) -> RegisteredRules:
    if config.rules_learning is None:
        raise IntegrityError("No rules policy in global_config; run rules-register first")
    return config.rules_learning


def _agent(global_config: RegisteredConfig, registered: RegisteredRules) -> AgentSettings:
    labeling = global_config.scopes.labeling_attempts.labeling_attempts
    if (
        labeling.batch.inference_mode != "plain"
        or labeling.batch.reasoning_effort != "none"
        or labeling.model.provider != "openai_compatible"
        or labeling.model.temperature != 0
    ):
        raise IntegrityError("Rules agents require registered plain OpenAI-compatible inference")
    return AgentSettings(
        model=labeling.model,
        backend_revision=labeling.batch.backend_revision,
        max_request_bytes=labeling.max_request_bytes,
        guide=registered.guide,
    )


def _output[T: ConfigArtifact](value: T) -> Output[T]:
    return Output(value, data_version=DataVersion(fingerprint(value.model_dump_json())))


def _pattern_agent(config: RegisteredConfig, approved: RegisteredRules) -> AgentSettings:
    agent = _agent(config, approved)
    model = agent.model.model_copy(update={"temperature": approved.registration.pattern_temperature})
    return agent.model_copy(update={"model": model, "guide": PATTERN_GUIDE})


def _split_sources(config: TrainConfig | None, split: str) -> MergeSettings:
    if config is None or not config.sources:
        raise IntegrityError(f"No configured {split} sources")
    return MergeSettings(category_digests={key: value.digest for key, value in config.sources_by_category().items()})


def rules_mappings() -> list[AssetsDefinition]:
    inputs = {"global_config": AssetIn(
        key=GLOBAL_CONFIG, dagster_type=REGISTERED_CONFIG_TYPE,
        partition_mapping=SpecificPartitionsPartitionMapping([CODEBENCH_DATASET_ID]),
    )}

    @asset(
        key=mapping_key("rules_train_sample"),
        group_name=RULES_SAMPLING_GROUP,
        tags={"stage": "rules_train_sample"},
        partitions_def=RULES_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesSampleSettings),
        ins=inputs,
    )
    def train_sample_settings(global_config: RegisteredConfig) -> Output[RulesSampleSettings]:
        rules = _approved(global_config).registration
        return _output(RulesSampleSettings(
            selection=rules.sample, sources=_split_sources(global_config.train, "train"),
            required_categories=tuple(sorted(rules.categories)),
        ))

    @asset(
        key=mapping_key("rules_test_sample"),
        group_name=RULES_SAMPLING_GROUP,
        tags={"stage": "rules_test_sample"},
        partitions_def=RULES_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesSampleSettings),
        ins=inputs,
    )
    def test_sample_settings(global_config: RegisteredConfig) -> Output[RulesSampleSettings]:
        rules = _approved(global_config).registration
        return _output(RulesSampleSettings(
            selection=rules.sample, sources=_split_sources(global_config.test, "test"),
        ))

    @asset(
        key=mapping_key("patterns_capture"),
        group_name=RULES_PATTERNS_GROUP,
        tags={"stage": "patterns_capture"},
        partitions_def=CAPTURE_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesPatternSettings),
        ins=inputs,
    )
    def patterns_settings(context: AssetExecutionContext, global_config: RegisteredConfig) -> Output[RulesPatternSettings]:
        approved = _approved(global_config)
        rules = approved.registration
        category = context.partition_key
        sources = _split_sources(global_config.train, "train")
        if category not in rules.categories or category not in sources.category_digests:
            raise IntegrityError("Pattern partition must have approved train sources")
        return _output(RulesPatternSettings(
            category=category,
            train_sample=RulesSampleSettings(
                selection=rules.sample, sources=sources, required_categories=tuple(sorted(rules.categories)),
            ),
            runtime=rules.runtime,
            agent=_pattern_agent(global_config, approved),
            batching=rules.pattern_batching,
            documentation=rules.pattern_documentation,
        ))

    @asset(
        key=mapping_key("rules_construction"),
        group_name=RULES_CONSTRUCTION_GROUP,
        tags={"stage": "rules_construction"},
        partitions_def=CAPTURE_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesConstructionSettings),
        ins=inputs,
    )
    def construction_settings(
        context: AssetExecutionContext, global_config: RegisteredConfig,
    ) -> Output[RulesConstructionSettings]:
        approved = _approved(global_config)
        rules = approved.registration
        if context.partition_key not in rules.categories:
            raise IntegrityError("Construction partition is not selected by the approved rules policy")
        return _output(RulesConstructionSettings(
            category=context.partition_key, runtime=rules.runtime, guide_sha256=rules.prompt_guide.sha256,
            snippet_library=approved.snippet_library,
            agent=_agent(global_config, approved),
            command_similarity=rules.pattern_batching.command_similarity,
        ))

    @asset(
        key=mapping_key("rules_finalize"),
        group_name=RULES_FINALIZATION_GROUP,
        tags={"stage": "rules_finalize"},
        partitions_def=RULES_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesFullFinalizeSettings),
        ins=inputs,
    )
    def finalize_settings(global_config: RegisteredConfig) -> Output[RulesFullFinalizeSettings]:
        approved = _approved(global_config)
        rules = approved.registration
        return _output(RulesFullFinalizeSettings(
            policy=LearningPolicy.project(rules), train_sources=_split_sources(global_config.train, "train"),
            runtime=rules.runtime,
            inference_digest=_agent(global_config, approved).inference_digest,
            non_deny_controls=rules.non_deny_controls,
            pattern_inference_digest=_pattern_agent(global_config, approved).inference_digest,
        ))

    @asset(
        key=mapping_key("rules_eval"),
        group_name=RULES_EVALUATION_GROUP,
        tags={"stage": "rules_eval"},
        partitions_def=RULES_PARTITIONS,
        io_manager_key=RULES_CONFIG_IO,
        dagster_type=mapping_type(RulesEvalSettings),
        ins=inputs,
    )
    def eval_settings(global_config: RegisteredConfig) -> Output[RulesEvalSettings]:
        rules = _approved(global_config).registration
        return _output(RulesEvalSettings(
            policy=LearningPolicy.project(rules), train_sources=_split_sources(global_config.train, "train"),
            test_sources=_split_sources(global_config.test, "test"),
            runtime=rules.runtime,
        ))

    return [
        train_sample_settings, test_sample_settings, patterns_settings, construction_settings,
        finalize_settings, eval_settings,
    ]
