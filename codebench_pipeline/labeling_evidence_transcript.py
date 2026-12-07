from dataclasses import dataclass, field
from hashlib import sha256
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling_protocol import OfferedPassages, ToolCall
from codebench_pipeline.labeling_local_retrieval import SEARCH_TOOL, SavedDocQuery
from codebench_pipeline.storage import IntegrityError, fingerprint

EvidenceDigest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_TEXT: Final = TypeAdapter(str, config=ConfigDict(strict=True))
_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])
_CALLS: Final = TypeAdapter(tuple[ToolCall, ...])
_FETCH_TOOLS: Final = frozenset({"page_fetch", "fetch_discovered"})
_TOOLS: Final = frozenset({"query", "score_tree", SEARCH_TOOL}) | _FETCH_TOOLS


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _Observation(_Frozen):
    message_index: int
    tool_call_id: str
    tool: str
    arguments: str
    content: str


class _Delivery(_Frozen):
    producer_turn: int
    observations: tuple[_Observation, ...]


class _FetchedPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    verbatim_passages: tuple[str, ...]
    evidence_ids: dict[str, EvidenceDigest]
    passage_ids: tuple[EvidenceDigest, ...] | None = None


class ProducerEvidence(_Frozen):
    """Replay ABI: live tool-result strings, not reconstructed or selected passages."""

    contract: Literal["producer-evidence-v1"] = "producer-evidence-v1"
    candidate_id: str
    row_input_fingerprint: EvidenceDigest
    deliveries: tuple[_Delivery, ...]
    strict_request_sha256: tuple[EvidenceDigest, ...] = Field(default=(), exclude_if=lambda hashes: not hashes)

    @property
    def sha256(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    def verify(self, candidate_id: str, row_fingerprint: str, expected_digest: str | None) -> None:
        if (self.candidate_id, self.row_input_fingerprint, self.sha256) != (
            candidate_id, row_fingerprint, expected_digest
        ):
            raise IntegrityError("Producer evidence transcript does not match its row binding or digest")

    def saved_document_search(self) -> tuple[SavedDocQuery, dict[str, OfferedPassages]] | None:
        results = [observation for delivery in self.deliveries for observation in delivery.observations
                   if observation.tool == SEARCH_TOOL]
        if not results:
            return None
        if len(results) != 1:
            raise IntegrityError("Producer transcript contains more than one saved-document search")
        result, = results
        found = TypeAdapter(dict[EvidenceDigest, _SavedPassage]).validate_python(
            _OBJECT.validate_json(result.content)["passages"]
        )
        return SavedDocQuery.model_validate_json(result.arguments), {
            ref: OfferedPassages(passage.url, (passage.quote,)) for ref, passage in found.items()
        }

    def citable_passages(self) -> dict[str, OfferedPassages]:
        """Only passages offered from an original fetch can authorize a citation."""
        saved = self.saved_document_search()
        pages = saved[1] if saved is not None else {}
        for delivery in self.deliveries:
            for observation in delivery.observations:
                if observation.tool not in _FETCH_TOOLS:
                    continue
                result = _OBJECT.validate_json(observation.content)
                if result.get("error") is not None or "page" not in result:
                    continue
                page = _FetchedPage.model_validate(result["page"])
                if not page.verbatim_passages and not page.evidence_ids:
                    continue
                if page.evidence_ids.keys() != {self.candidate_id} or not page.verbatim_passages:
                    raise IntegrityError("Producer received fetched passages outside its row")
                identity = page.evidence_ids[self.candidate_id]
                if page.passage_ids is not None:
                    if len(set(page.passage_ids)) != len(page.passage_ids) or len(page.passage_ids) != len(page.verbatim_passages):
                        raise IntegrityError("Extracted passages do not identify their individual ranges")
                    for ref, quote in zip(page.passage_ids, page.verbatim_passages, strict=True):
                        item = OfferedPassages(page.url, (quote,))
                        if pages.setdefault(ref, item) != item:
                            raise IntegrityError("Inconsistent extracted passage delivery")
                    continue
                offered = OfferedPassages(page.url, page.verbatim_passages)
                if pages.setdefault(identity, offered) != offered:
                    raise IntegrityError("Producer received inconsistent passages for one evidence ID")
        return pages


class _SavedPassage(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    quote: str


@dataclass(slots=True)
class EvidenceDelivery:
    """Accumulate immutable results from dispatches, or from complete archived wire requests."""

    candidate_id: str
    row_input_fingerprint: str
    _previous: dict[int, _Observation] = field(default_factory=dict, init=False)
    _deliveries: list[_Delivery] = field(default_factory=list, init=False)
    _strict_request_sha256: list[str] = field(default_factory=list, init=False)
    _turn: int = field(default=0, init=False)

    @classmethod
    def for_composition(cls, source: ProducerEvidence) -> "EvidenceDelivery":
        delivery = cls(source.candidate_id, source.row_input_fingerprint)
        delivery._deliveries.extend(source.deliveries)
        delivery._strict_request_sha256.extend(source.strict_request_sha256)
        return delivery

    def record(self, request: bytes, *, strict_wire: bool = False) -> None:
        messages = _MESSAGES.validate_python(_OBJECT.validate_json(request).get("messages"))
        if len(messages) < 2 or (messages[0].get("role"), messages[1].get("role")) != ("system", "user"):
            raise IntegrityError("Producer request has no row payload")
        row = _OBJECT.validate_json(_TEXT.validate_python(messages[1].get("content")))
        candidate = _OBJECT.validate_python(row.get("candidate"))
        if (candidate.get("candidate_id"), row.get("row_input_fingerprint")) != (
            self.candidate_id, self.row_input_fingerprint
        ):
            raise IntegrityError("Producer request does not match the evidence row")

        observations: dict[int, _Observation] = {}
        pending: tuple[ToolCall, ...] = ()
        for index, message in enumerate(messages[2:], start=2):
            match message.get("role"):
                case "tool" if pending and message.get("tool_call_id") == pending[0].id:
                    call, *rest = pending
                    pending = tuple(rest)
                    if call.function.name in _TOOLS:
                        observations[index] = _Observation(
                            message_index=index,
                            tool_call_id=call.id,
                            tool=call.function.name,
                            arguments=call.function.arguments,
                            content=_TEXT.validate_python(message.get("content")),
                        )
                case "assistant" if not pending:
                    pending = _CALLS.validate_python(message.get("tool_calls", []), strict=False)
                case "user" if not pending:
                    pass
                case _:
                    raise IntegrityError("Producer tool results are missing or out of call order")
        if pending or not self._previous.keys() <= observations.keys():
            raise IntegrityError("Producer tool history was omitted from a dispatch")

        changes: list[_Observation] = []
        for index, observation in observations.items():
            previous = self._previous.get(index)
            if previous == observation:
                continue
            if previous is not None and (
                previous.tool != "score_tree"
                or previous.model_copy(update={"content": observation.content}) != observation
                or _OBJECT.validate_json(observation.content).get("kind") != "stale_evidence"
            ):
                raise IntegrityError("Producer rewrote a previously delivered observation")
            changes.append(observation)
        if changes:
            self._deliveries.append(_Delivery(producer_turn=self._turn, observations=tuple(changes)))
        self._previous = observations
        self.record_without_observations(request, strict_wire=strict_wire)

    def record_without_observations(self, request: bytes, *, strict_wire: bool) -> None:
        if strict_wire:
            self._strict_request_sha256.append(sha256(request).hexdigest())
        self._turn += 1

    def freeze(self) -> ProducerEvidence:
        return ProducerEvidence(
            candidate_id=self.candidate_id,
            row_input_fingerprint=self.row_input_fingerprint,
            deliveries=tuple(self._deliveries),
            strict_request_sha256=tuple(self._strict_request_sha256),
        )
