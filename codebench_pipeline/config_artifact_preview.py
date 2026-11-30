from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from codebench_pipeline.artifact_schemas import ArtifactSchema, json_artifact_schema
from codebench_pipeline.data_view_models import DatasetViewError
from codebench_pipeline.human_review import HumanReviewError
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_artifact_reader import (
    decode_rules_output,
    public_model_schema,
    public_model_value,
)
from codebench_pipeline.stage_configuration import DeclaredGlobalConfig
from codebench_pipeline.storage import IntegrityError, open_directory, open_regular_file

MAX_CONFIG_FILE_BYTES: Final = 32 * 1024 * 1024
MAX_CONFIG_VALUE_BYTES: Final = 3 * 1024 * 1024
CONFIG_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON = TypeAdapter(JsonValue)


@dataclass(frozen=True, slots=True)
class ConfigPreview:
    digest: Digest
    value: JsonValue
    schema: ArtifactSchema


def read_config_preview(
    path: Path,
    snapshot_id: Digest | None,
    *,
    contracts: tuple[type[BaseModel], ...],
    digest: Digest | None,
    private: bool,
) -> ConfigPreview:
    """Read a persisted model, using typed disclosure for private run outputs."""
    try:
        with open_directory(path.parent) as directory, open_regular_file(directory, path.name) as source:
            payload = source.read() if private else source.read(MAX_CONFIG_FILE_BYTES + 1)
    except (OSError, IntegrityError):
        raise DatasetViewError("not_materialized", "This config has no persisted output") from None
    if not private and len(payload) > MAX_CONFIG_FILE_BYTES:
        raise DatasetViewError("not_ready", "This persisted config exceeds the inspector read limit.")
    stored_digest = sha256(payload)
    if digest is not None and stored_digest != digest:
        raise DatasetViewError("not_materialized", "This config differs from its materialization")
    if snapshot_id is not None and snapshot_id != stored_digest:
        raise HumanReviewError("stale", "The artifact changed; refresh before continuing")

    if private:
        model = decode_rules_output(payload, contracts)
        value = public_model_value(model, _JSON.validate_json(payload))
        return ConfigPreview(stored_digest, value, json_artifact_schema(value, public_model_schema(type(model))))

    value = _JSON.validate_json(payload)
    declared = None
    if contracts:
        contract = contracts[0]
        try:
            model = contract.model_validate_json(payload, strict=True)
        except (ValidationError, IntegrityError):
            if contract is DeclaredGlobalConfig and isinstance(value, dict):
                # Historical global settings cannot supply an untyped rules policy.
                value.pop("rules_learning", None)
        else:
            value = public_model_value(model, value)
            declared = public_model_schema(contract)
    schema = json_artifact_schema(value, declared)
    if not isinstance(value, dict):
        return ConfigPreview(stored_digest, value, schema)
    preview: dict[str, JsonValue] = {}
    remaining = MAX_CONFIG_VALUE_BYTES - 2
    for name, field in value.items():
        size = len(CONFIG_OBJECT.dump_json({name: field})) - 2 + bool(preview)
        if size <= remaining:
            preview[name] = field
            remaining -= size

    if len(preview) < len(value):
        schema = ArtifactSchema(
            source=schema.source,
            schema={**schema.schema_, "x-codebench-truncated": True},
        )
    return ConfigPreview(stored_digest, preview, schema)
