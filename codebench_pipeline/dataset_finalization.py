import json
import re

from dagster import (
    AssetsDefinition,
)
from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.category_eligibility import category_eligible_annotations as filter_category
from codebench_pipeline.collection_merge import collection_merge_asset, merge_candidates
from codebench_pipeline.dataframe_schemas import (
    ProposedAnnotationsTable,
    frame_records,
    validated_frame,
)
from codebench_pipeline.dataset_collection_binding import (
    FINALIZATION_BINDING,
    authorize_finalization_output,
    available_candidates,
    finalization_binding,
)
from codebench_pipeline.dataset_config import DeduplicationPolicy
from codebench_pipeline.finalization_table_asset import FinalizationTable, finalization_table_assets

__all__ = [
    "FINALIZATION_BINDING",
    "authorize_finalization_output",
    "available_candidates",
    "deduplicate_annotations",
    "finalization_assets",
    "finalization_binding",
    "merge_candidates",
    "normalized_command",
]


def normalized_command(command: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:@%+=,\- \t]+", command) is None:
        return command
    return re.sub(r"[ \t]+", " ", command).strip(" ")


def deduplicate_annotations(
    annotations: DataFrame[ProposedAnnotationsTable],
    policy: DeduplicationPolicy = DeduplicationPolicy(),
) -> DataFrame[ProposedAnnotationsTable]:
    normalize = policy.normalize_safe_whitespace
    reason = "exact_normalized_command_and_annotation" if normalize else "exact_command_and_annotation"
    survivors: dict[str, dict[str, JsonValue]] = {}
    identities: list[tuple[str, str, str]] = []
    provenance = {
        "candidate_id",
        "source_id",
        "source_url",
        "source_position",
        "source_weight",
        "transformations",
        "command",
    }
    for row in frame_records(annotations):
        identifier = str(row["candidate_id"])
        command = str(row["command"])
        normalized = normalized_command(command) if normalize else command
        key = json.dumps(
            {
                "command": normalized,
                "documentation": annotations.attrs.get("row_documentation", {}).get(identifier, []),
                **{name: value for name, value in row.items() if name not in provenance},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        identities.append((identifier, normalized, key))
        survivor = survivors.setdefault(key, row)
        weight, incumbent_weight = row.get("source_weight"), survivor.get("source_weight")
        if isinstance(weight, float) and isinstance(incumbent_weight, float) and weight > incumbent_weight:
            survivors[key] = row
    duplicates: list[JsonValue] = [
        {
            "duplicate_id": identifier,
            "survivor_id": survivors[key]["candidate_id"],
            "normalized_command": normalized,
            "reason": reason,
        }
        for identifier, normalized, key in identities
        if identifier != survivors[key]["candidate_id"]
    ]
    result = validated_frame(list(survivors.values()), ProposedAnnotationsTable)
    result.attrs = {**annotations.attrs, "duplicates": duplicates}
    return result


def deduplicated_annotations(
    proposed_annotations: DataFrame[ProposedAnnotationsTable], policy: DeduplicationPolicy
) -> FinalizationTable:
    frame = deduplicate_annotations(proposed_annotations, policy)
    return FinalizationTable(frame, TypeAdapter(JsonValue).validate_python(frame.attrs["duplicates"]))


def category_eligible_annotations(
    deduplicated_annotations: DataFrame[ProposedAnnotationsTable], category_id: str
) -> FinalizationTable:
    frame = filter_category(deduplicated_annotations, category_id)
    return FinalizationTable(
        frame, TypeAdapter(JsonValue).validate_python(frame.attrs["category_exclusions"])
    )


def finalization_assets() -> list[AssetsDefinition]:
    return [
        collection_merge_asset(),
        *finalization_table_assets(deduplicated_annotations, category_eligible_annotations),
    ]
