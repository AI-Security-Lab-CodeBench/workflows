"""Row contracts shared by batch inference, grounding, and checkpoint storage."""

from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import ConfigDict, Field, JsonValue

from codebench_pipeline.grounding_tools import DocumentationQuery
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.models import FrozenModel, SemanticSnippet

_SCORE_ARTIFACT: Final = (
    r"^(turn-[0-9]{2,}/(request|raw_response)\.json|"
    r"grounding/(pages/[a-f0-9]{64}|operation-[0-9]{3,}/"
    r"(request|arguments|receipt|provider-incidents))\.json)$"
)


class ScoreReceipt(FrozenModel):
    model_config = ConfigDict(strict=True, ser_json_bytes="base64", val_json_bytes="base64")

    conversation_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    artifacts: dict[Annotated[str, Field(pattern=_SCORE_ARTIFACT)], bytes] = Field(min_length=1)


class RowEvidence(FrozenModel):
    model_config = ConfigDict(strict=True)

    evidence_id: str
    snippet: SemanticSnippet
    provider_metadata: JsonValue = None


@dataclass(frozen=True, slots=True)
class BatchRow:
    attempt: LabelingAttempt
    evidence: list[RowEvidence]
    queries: list[DocumentationQuery]
    files: dict[str, bytes]
    score_receipt: Annotated[ScoreReceipt | None, Field(exclude_if=lambda value: value is None)] = None
