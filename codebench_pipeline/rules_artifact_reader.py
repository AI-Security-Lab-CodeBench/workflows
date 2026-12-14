from collections.abc import Sequence
from functools import cache
from typing import Final, cast

from dagster import PartitionsDefinition
from pydantic import BaseModel, ConfigDict, JsonValue, RootModel, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema

from codebench_pipeline.config_assets import mapping_key
from codebench_pipeline.data_view_models import DatasetViewError
from codebench_pipeline.models import Digest
from codebench_pipeline.rules_artifacts import FinalizedRules, RulesCaptureArtifact, RulesDedupArtifact
from codebench_pipeline.rules_authoring import TreeRead
from codebench_pipeline.rules_construction import Construction, ConstructionFinish
from codebench_pipeline.rules_contracts import (
    Category,
    Diagnostic,
    EvaluatedRow,
    EvaluationInput,
    FinalizeSubmission,
    Fixture,
    NativeRule,
)
from codebench_pipeline.rules_finalization import ConstructionDedup
from codebench_pipeline.rules_grader import Grade
from codebench_pipeline.rules_learning import CaptureResult
from codebench_pipeline.rules_patterns import PatternCapture
from codebench_pipeline.rules_registration_config import (
    HistoricalRegisteredRules,
    HistoricalRulesPolicy,
    RegisteredRules,
    RulesPolicy,
    RulesRuntime,
    SplitPin,
)
from codebench_pipeline.rules_sampling import RulesSample
from codebench_pipeline.rules_settings import (
    CAPTURE_PARTITIONS,
    RULES_PARTITIONS,
    AgentSettings,
    LearningPins,
    LearningPolicy,
    RulesCaptureSettings,
    RulesConstructionSettings,
    RulesDedupSettings,
    RulesEvalSettings,
    RulesFinalizeSettings,
    RulesFullFinalizeSettings,
    RulesPatternSettings,
    RulesSampleSettings,
)
from codebench_pipeline.rules_similarity import AgentRun, CaptureDecision
from codebench_pipeline.rules_snippets import Snippet
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.table_query import QueryModel
from codebench_pipeline.train_config import MergeSettings

_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class HistoricalCaptureSettings(QueryModel):
    model_config = ConfigDict(extra="ignore")

    category: Category
    runtime: RulesRuntime
    pins: LearningPins | None = None
    guide_sha256: Digest | None = None
    sources_digest: Digest | None = None


class HistoricalLearningSettings(QueryModel):
    model_config = ConfigDict(extra="ignore")

    runtime: RulesRuntime
    pins: LearningPins | None = None
    policy: LearningPolicy | None = None
    test: SplitPin | None = None
    category_sources_digests: dict[Category, Digest] | None = None
    train_sources: MergeSettings | None = None
    test_sources: MergeSettings | None = None


class HistoricalRulesCapture(QueryModel):
    model_config = ConfigDict(extra="ignore")

    result: CaptureResult
    category: Category | None = None
    pins: LearningPins | None = None
    sources_digest: Digest | None = None
    guide_sha256: Digest | None = None
    inference_digest: Digest | None = None


# Retired producers have no Dagster output declaration left to inspect. For
# changed producers, try their current declaration before these older contracts.
LEGACY_RULES_OUTPUTS: Final[dict[tuple[str, ...], tuple[type[BaseModel], ...]]] = {
    ("codebench", "rules_registration"): (HistoricalRegisteredRules,),
    ("codebench", "rules_capture"): (RulesCaptureArtifact, HistoricalRulesCapture),
    ("codebench", "rules_dedup"): (RulesDedupArtifact,),
    tuple(mapping_key("rules_capture").path): (RulesCaptureSettings, HistoricalCaptureSettings),
    tuple(mapping_key("rules_dedup").path): (RulesDedupSettings, HistoricalLearningSettings),
    tuple(mapping_key("rules_finalize").path): (RulesFinalizeSettings, HistoricalLearningSettings),
    tuple(mapping_key("rules_eval").path): (HistoricalLearningSettings,),
}

RETIRED_RULES_PARTITIONS: Final[dict[tuple[str, ...], PartitionsDefinition]] = {
    ("codebench", "rules_registration"): RULES_PARTITIONS,
    ("codebench", "rules_capture"): CAPTURE_PARTITIONS,
    tuple(mapping_key("rules_capture").path): CAPTURE_PARTITIONS,
    tuple(mapping_key("rules_dedup").path): RULES_PARTITIONS,
}

PUBLIC_RULES_OUTPUT_TYPES: Final[frozenset[type[BaseModel]]] = frozenset({
    RegisteredRules, HistoricalRegisteredRules, PatternCapture, Construction, ConstructionDedup,
    FinalizedRules, RulesCaptureArtifact, RulesDedupArtifact, RulesCaptureSettings, RulesPatternSettings,
    RulesConstructionSettings, RulesDedupSettings, RulesFinalizeSettings, RulesFullFinalizeSettings, RulesEvalSettings,
})
HIDDEN_RULES_OUTPUT_TYPES: Final[frozenset[type[BaseModel]]] = frozenset({
    AgentSettings, RulesSample, RulesSampleSettings,
})

# Allowlist sensitive model fields everywhere they occur, including when a
# private model is nested in a public config. Internal settings, raw command
# inputs and agent/provider text have no public serialization.
_POLICY_FIELDS: Final = frozenset({
    "categories", "runtime", "prompt_guide", "snippet_library_sha256", "sample", "pattern_batching", "pattern_temperature",
})
_PUBLIC_FIELDS: Final[dict[type[BaseModel], frozenset[str]]] = {
    RegisteredRules: frozenset({"registration", "digest", "snippet_library"}),
    HistoricalRegisteredRules: frozenset({"registration", "digest", "snippet_library"}),
    RulesPolicy: _POLICY_FIELDS,
    HistoricalRulesPolicy: _POLICY_FIELDS | {"train", "test"},
    HistoricalRulesCapture: frozenset({
        "result", "category", "pins", "sources_digest", "guide_sha256", "inference_digest",
    }),
    HistoricalCaptureSettings: frozenset({"category", "runtime", "pins", "guide_sha256", "sources_digest"}),
    HistoricalLearningSettings: frozenset({
        "runtime", "pins", "policy", "test", "category_sources_digests", "train_sources", "test_sources",
    }),
    RulesRuntime: frozenset({"version"}),
    RulesCaptureSettings: frozenset({"category", "sources_digest", "guide_sha256", "runtime"}),
    RulesPatternSettings: frozenset({"category", "runtime"}),
    RulesConstructionSettings: frozenset({"category", "runtime", "guide_sha256", "snippet_library"}),
    Snippet: frozenset({"id", "scope", "result"}),
    RulesDedupSettings: frozenset({"policy", "test_sources", "runtime"}),
    RulesFullFinalizeSettings: frozenset({
        "policy", "test_sources", "runtime", "inference_digest", "pattern_inference_digest",
    }),
    Grade: frozenset({"verdict"}),
    AgentSettings: frozenset(),
    AgentRun: frozenset({"guide_sha256", "request_sha256", "status", "failures"}),
    Diagnostic: frozenset({"code", "phase", "rule_id", "field", "line", "column"}),
    NativeRule: frozenset({"id", "scope", "labels"}),
    Fixture: frozenset({"expected", "context"}),
    EvaluationInput: frozenset({"id", "context"}),
    EvaluatedRow: frozenset({"input", "expected", "actual", "rule_ids", "basis", "error"}),
    TreeRead: frozenset({"node_path", "field"}),
    ConstructionFinish: frozenset({"status"}),
    CaptureDecision: frozenset({
        "batch_id", "rules", "run", "descriptor_sha256", "recovery_reason", "prior_runs",
    }),
    FinalizeSubmission: frozenset({"drop", "add"}),
}


class PublicArtifactSchema(GenerateJsonSchema):
    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        public = _PUBLIC_FIELDS.get(schema["cls"])
        if public is None or schema["schema"]["type"] != "model-fields":
            return super().model_schema(schema)
        fields = cast(core_schema.ModelFieldsSchema, schema["schema"]).copy()
        fields["fields"] = {name: field for name, field in fields["fields"].items() if name in public}
        result = schema.copy()
        result["schema"] = fields
        return super().model_schema(result)


@cache
def public_model_schema(model: type[BaseModel]) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_python(model.model_json_schema(schema_generator=PublicArtifactSchema))


def public_model_value(typed: object, serialized: JsonValue) -> JsonValue:
    if isinstance(typed, RootModel):
        return public_model_value(cast(RootModel[object], typed).root, serialized)
    if isinstance(typed, BaseModel) and isinstance(serialized, dict):
        public = _PUBLIC_FIELDS.get(type(typed))
        fields = {
            field.serialization_alias or name: name
            for name, field in type(typed).model_fields.items()
        }
        return {
            alias: public_model_value(getattr(typed, fields[alias]), value) if alias in fields else value
            for alias, value in serialized.items()
            if public is None or fields.get(alias) in public
        }
    if isinstance(typed, (list, tuple)) and isinstance(serialized, list):
        items = cast(Sequence[object], typed)
        return [public_model_value(item, value) for item, value in zip(items, serialized, strict=True)]
    if isinstance(typed, dict) and isinstance(serialized, dict):
        typed_items = {str(key): item for key, item in cast(dict[object, object], typed).items()}
        return {key: public_model_value(typed_items.get(key), value) for key, value in serialized.items()}
    return serialized


def decode_rules_output(payload: bytes, contracts: tuple[type[BaseModel], ...]) -> BaseModel:
    """Never fall back to raw JSON for a private run output."""
    for contract in contracts:
        try:
            return contract.model_validate_json(payload, strict=True)
        except (ValidationError, IntegrityError):
            continue
    raise DatasetViewError("not_materialized", "This rules output cannot be verified")
