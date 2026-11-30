from dataclasses import dataclass
from functools import cache
from typing import Annotated, Literal, TypeAliasType, get_args, get_origin, get_type_hints

import pandera.pandas as pa
import pyarrow as arrow
from dagster import AssetsDefinition, Definitions, OpDefinition, Output, PartitionsDefinition
from dagster._core.definitions.decorators.op_decorator import DecoratedOpFunction
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from pandera.typing import DataFrame, Series
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from codebench_pipeline.dataframe_io import open_parquet
from codebench_pipeline.dataframe_schemas import LabelingAttemptsTable
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.table_query import QueryModel

_JSON_VALIDATOR: type[Validator] = Draft202012Validator


class ArtifactSchema(QueryModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", serialize_by_alias=True)

    source: Literal["declared", "storage"]
    schema_: dict[str, JsonValue] = Field(alias="schema")


@dataclass(frozen=True, slots=True)
class ArtifactOutput:
    manager_key: str
    name: str
    partitions: PartitionsDefinition | None
    model: type[BaseModel] | type[pa.DataFrameModel] | None


def _output_model(annotation: object) -> type[BaseModel] | type[pa.DataFrameModel] | None:
    while True:
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif get_origin(annotation) in (Annotated, Output, DataFrame):
            annotation = get_args(annotation)[0]
        elif isinstance(annotation, type) and issubclass(annotation, (BaseModel, pa.DataFrameModel)):
            return annotation
        else:
            return None


def artifact_outputs(definitions: Definitions) -> dict[tuple[str, ...], ArtifactOutput]:
    outputs: dict[tuple[str, ...], ArtifactOutput] = {}
    for asset in definitions.assets or ():
        if not isinstance(asset, AssetsDefinition):
            continue
        for key in asset.keys:
            node = asset.node_def
            name = asset.get_output_name_for_asset_key(key)
            model = _output_model(node.output_def_named(name).dagster_type.typing_type)
            if (
                model is None
                and len(asset.keys) == 1
                and isinstance(node, OpDefinition)
                and isinstance(node.compute_fn, DecoratedOpFunction)
            ):
                model = _output_model(get_type_hints(node.compute_fn.decorated_fn).get("return"))
            outputs[tuple(key.path)] = ArtifactOutput(
                asset.get_io_manager_key_for_asset_key(key), name, asset.get_asset_spec(key).partitions_def, model
            )
    return outputs


@cache
def declared_artifact_schema(model: type[BaseModel] | type[pa.DataFrameModel]) -> dict[str, JsonValue]:
    if issubclass(model, pa.DataFrameModel):
        return declared_table_schema(model)
    return TypeAdapter(dict[str, JsonValue]).validate_python(model.model_json_schema())


def declared_artifact_schemas(definitions: Definitions) -> dict[tuple[str, ...], dict[str, JsonValue]]:
    return {
        key: declared_artifact_schema(output.model)
        for key, output in artifact_outputs(definitions).items() if output.model is not None
    }


def declared_table_schema(model: type[pa.DataFrameModel]) -> dict[str, JsonValue]:
    table = model.to_schema()
    annotations = {
        str(getattr(model, name)): get_args(series)[0]
        for name, annotation in get_type_hints(model).items()
        for series in (annotation, *get_args(annotation))
        if get_origin(series) is Series
    }
    if issubclass(model, LabelingAttemptsTable):
        for name in ("label", "documentation"):
            annotations[name] = LabelingAttempt.model_fields[name].rebuild_annotation()
    column_schemas, definitions = TypeAdapter.json_schemas(
        (name, "validation", TypeAdapter(annotations[name])) for name in table.columns
    )
    json_object = TypeAdapter(dict[str, JsonValue])
    properties: dict[str, JsonValue] = {}
    for name, column in table.columns.items():
        field = json_object.validate_python(column_schemas[name, "validation"])
        for check in column.checks:
            statistics = check.statistics
            match check.name:
                case "isin":
                    field["enum"] = list(statistics["allowed_values"])
                case "equal_to":
                    field["const"] = statistics["value"]
                case "greater_than_or_equal_to":
                    field["minimum"] = statistics["min_value"]
                case "less_than_or_equal_to":
                    field["maximum"] = statistics["max_value"]
                case "str_matches":
                    field["pattern"] = statistics["pattern"]
                case _:
                    continue
        if column.description:
            field["description"] = column.description
        if column.unique:
            field["x-column-unique"] = True
        properties[name] = {"anyOf": [field, {"type": "null"}]} if column.nullable else field
    return {
        **json_object.validate_python(definitions),
        "title": model.__name__,
        "type": "object",
        "properties": properties,
        "required": [name for name, column in table.columns.items() if column.required],
        "additionalProperties": not table.strict,
    }


def storage_field_schema(field: "arrow.Field[arrow.DataType]") -> dict[str, JsonValue]:
    dtype = field.type
    schema: dict[str, JsonValue] = {}
    if arrow.types.is_dictionary(dtype):
        return storage_field_schema(arrow.field(field.name, dtype.value_type, field.nullable))
    if arrow.types.is_boolean(dtype):
        schema = {"type": "boolean"}
    elif arrow.types.is_integer(dtype):
        schema = {"type": "integer"}
    elif arrow.types.is_floating(dtype) or arrow.types.is_decimal(dtype):
        schema = {"type": "number"}
    elif arrow.types.is_string(dtype) or arrow.types.is_large_string(dtype):
        schema = {"type": "string"}
    elif arrow.types.is_null(dtype):
        return {"type": "null"}
    elif (
        arrow.types.is_list(dtype)
        or arrow.types.is_large_list(dtype)
        or arrow.types.is_fixed_size_list(dtype)
    ):
        schema = {"type": "array", "items": storage_field_schema(dtype.value_field)}
        if arrow.types.is_fixed_size_list(dtype):
            schema.update(minItems=dtype.list_size, maxItems=dtype.list_size)
    elif arrow.types.is_struct(dtype):
        children: list["arrow.Field[arrow.DataType]"] = list(dtype)
        schema = {
            "type": "object",
            "properties": {child.name: storage_field_schema(child) for child in children},
            "required": [child.name for child in children],
            "additionalProperties": False,
        }
    elif arrow.types.is_temporal(dtype):
        schema = {"type": "number"}
    if field.nullable and schema:
        return {"anyOf": [schema, {"type": "null"}]}
    return schema


def table_artifact_schema(
    payload: bytes, columns: tuple[str, ...], declared: dict[str, JsonValue] | None
) -> ArtifactSchema:
    properties = declared.get("properties") if declared is not None else None
    required = declared.get("required") if declared is not None else None
    if (
        declared is not None
        and isinstance(properties, dict)
        and isinstance(required, list)
        and set(required) <= set(columns) <= properties.keys()
    ):
        return ArtifactSchema(source="declared", schema=declared)
    with open_parquet(payload) as parquet_file:
        stored = parquet_file.schema_arrow
    fields: list["arrow.Field[arrow.DataType]"] = list(stored)
    storage_properties: dict[str, JsonValue] = {}
    for name in columns:
        index = stored.get_field_index(name)
        if index == -1:
            raise KeyError(f"Column {name} does not exist in schema")
        storage_properties[name] = storage_field_schema(fields[index])
    return ArtifactSchema(
        source="storage",
        schema={
            "title": "Stored artifact row",
            "type": "object",
            "properties": storage_properties,
            "required": list(columns),
            "additionalProperties": False,
        },
    )


def json_artifact_schema(value: JsonValue, declared: dict[str, JsonValue] | None) -> ArtifactSchema:
    if declared is not None and _JSON_VALIDATOR(declared).is_valid(value):
        return ArtifactSchema(source="declared", schema=declared)
    if isinstance(value, dict):
        return ArtifactSchema(
            source="storage",
            schema={
                "title": "Stored JSON artifact",
                "type": "object",
                "properties": {name: {} for name in value},
                "required": list(value),
                "additionalProperties": False,
            },
        )
    return ArtifactSchema(source="storage", schema={"title": "Stored JSON artifact"})


# Compatibility for code using the original name of the JSON storage schema.
rules_artifact_schema = json_artifact_schema
