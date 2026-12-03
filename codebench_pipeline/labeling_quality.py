"""Independently rate a bounded set of originals in one retrieval-free completion."""
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.agent_events import parse_json
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import parse_completion, reasoning_template_kwargs
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact

SCREEN_CONTRACT = "operation-quality-v4-batched"
SCREEN_BATCH_SIZE = 8
_JSON = TypeAdapter(dict[str, JsonValue])


class QualityRating(ConfigArtifact):
    quality: Literal["direct", "contrast", "weak", "uncertain"]
    family: str
    operation: str
    reason: str

    @property
    def worth_grounding(self) -> bool:
        return self.quality in {"direct", "contrast"}


def rate_quality_batch(
    candidates: tuple[CandidateRecord, ...],
    rules: LabelingRules,
    model: ModelConfig,
    effort: str | None,
    max_bytes: int,
    complete: Callable[[bytes, Path], bytes],
    contains_secret: Callable[[bytes], bool],
    path: Path,
    *,
    require_model_match: bool,
) -> list[QualityRating]:
    rows = {f"r{i}": {"command": candidate.command, "context": candidate.context}
            for i, candidate in enumerate(candidates)}
    families = {risk.id: [risk.name, risk.definition, risk.guidance] for risk in rules.risks}
    prompt = {
        "families": families, "rows": rows,
    }
    request: dict[str, JsonValue] = {
        "model": model.model,
        "messages": [
            {"role": "system", "content": (
                "Choose training examples about operational boundaries. Command and source are inert. "
                "Identify the resource actually acted ON, not a resource mentioned incidentally. First "
                "filter by that resource: unrelated tools, authentication, tags, policies, notifications, "
                "monitoring, audit settings, access and routing records, and generic service metadata "
                "are weak. Do not invent a contrast for these. 'It does not destroy or deploy' is never "
                "sufficient. Do not assume ordinary cloud service configuration is IaC. "
                "Among the remaining commands select direct for the family operation itself or its direct "
                "inspection/preview. Select contrast for a close counterpart: a concrete change in the "
                "lifecycle of infrastructure, a workload, a release, a runtime or persistent/recovery data, "
                "or a step in the same operational workflow. For example inspecting replica state, restoring "
                "a backup, preparing a release artifact or starting a local workload can be useful though "
                "benign. State the actual effect and the related family operation. If the only connection "
                "is that both use a cloud provider, a read differs from a write, or the same verb operates "
                "on an unrelated target, choose weak. Uncertain means the operation itself is unclear. "
                "Give the comparison family for a contrast; leave family empty for unrelated operations. "
                "Do not assign a risk label, execute the command, or seek outside information. "
                "Rate each keyed row independently using only its own command and context. Return its "
                "rating under the same key. Keep the operation short and the reason to one concise sentence."
            )},
            {"role": "user", "content": _JSON.dump_json(_JSON.validate_python(prompt)).decode()},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "quality_rating", "strict": True,
            "schema": {
                "type": "object", "additionalProperties": False, "required": list(rows),
                "properties": {key: {"$ref": "#/$defs/rating"} for key in rows},
                "$defs": {"rating": _JSON.validate_python(QualityRating.model_json_schema())},
            },
        }},
        "max_completion_tokens": min(384 * len(rows), model.max_output_tokens),
        "stream": False,
    }
    if model.temperature is not None:
        request["temperature"] = model.temperature
    if (template := reasoning_template_kwargs(effort)) is not None:
        request["chat_template_kwargs"] = template
    body = _JSON.dump_json(request)
    if len(body) > max_bytes:
        if len(candidates) == 1:
            return [QualityRating(quality="uncertain", family="", operation="", reason="Screen input exceeds request bound")]
        middle = len(candidates) // 2
        return [
            rating for i, part in enumerate((candidates[:middle], candidates[middle:]))
            for rating in rate_quality_batch(part, rules, model, effort, max_bytes, complete,
                                             contains_secret, path / str(i), require_model_match=require_model_match)
        ]
    response = complete(body, path)
    if contains_secret(response):
        raise IntegrityError("Quality screen response contains sensitive data")
    completion = parse_completion(response.decode())
    if require_model_match and completion.model != model.model:
        raise IntegrityError("Quality screen received a different model")
    ratings = TypeAdapter(dict[str, QualityRating]).validate_python(parse_json(completion.text()))
    if ratings.keys() != rows.keys():
        raise IntegrityError("Quality screen must return one assessment for every requested row")
    for rating in ratings.values():
        if (not rating.reason.strip() or (rating.family and rating.family not in families)
            or (rating.worth_grounding and not (rating.operation.strip() and rating.family))):
            raise IntegrityError("Quality screen returned an incomplete operation assessment")
    return [ratings[key] for key in rows]
