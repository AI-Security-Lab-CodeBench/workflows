from pandera.typing import DataFrame
from pydantic import JsonValue

from codebench_pipeline.dataframe_schemas import ProposedAnnotationsTable, frame_records, validated_frame
from codebench_pipeline.review_policy import category_exclusion_reasons


def category_eligible_annotations(
    annotations: DataFrame[ProposedAnnotationsTable], category_id: str
) -> DataFrame[ProposedAnnotationsTable]:
    retained: list[dict[str, JsonValue]] = []
    exclusions: list[JsonValue] = []
    for row in frame_records(annotations):
        reasons = category_exclusion_reasons(
            row["category_id"], category_id, row["risk_id"], row["decision"], row["category_confidence"],
        )
        if reasons:
            exclusions.append({"candidate_id": row["candidate_id"], "reasons": [*reasons]})
        else:
            retained.append(row)
    result = validated_frame(retained, ProposedAnnotationsTable)
    result.attrs = {**annotations.attrs, "category_exclusions": exclusions}
    return result
