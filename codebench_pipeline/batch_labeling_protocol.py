import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from codebench_pipeline.batch_labeling_rows import RowEvidence
from codebench_pipeline.dataset_records import (
    OTHER_RISK_ID,
    CandidateRecord,
    LabelDecision,
    LabelPolicy,
    label_risk_ids,
)
from codebench_pipeline.grounding_tools import GroundingOrigins
from codebench_pipeline.labeling_claims import DecisionReasons, Digest
from codebench_pipeline.labeling_local_retrieval import SavedSpan
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.live_grounding import LivePage, trusted_live_url
from codebench_pipeline.models import SemanticSnippet
from codebench_pipeline.scoring_tree import (
    Answer,
    EnabledTree,
    OptionId,
    PacketError,
    ScorePacket,
    Support,
    evaluate_tree,
)
from codebench_pipeline.storage import IntegrityError, fingerprint

ROW_LABELING_CONTRACT: Final = "independent-row-react-v1"
ROW_LABELING_POLICY: Final = "advisory-risk-hints-v1"
SCORING_TREE_CONTRACT: Final = "native-score-tree-v3"
_MAX_SCORE_ARGUMENT_BYTES: Final = 8192
_MAX_SCORE_SUPPORT: Final = 2
_SCORE_PASSAGE_REF_HEX_LENGTH: Final = 24
_ScorePassageRef = Annotated[str, Field(max_length=1 + _SCORE_PASSAGE_REF_HEX_LENGTH)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class SubmittedOutcome(_Strict):
    candidate_id: str
    row_input_fingerprint: str
    label: LabelDecision | None
    evidence_ids: list[str] = Field(max_length=8)
    grounding_quotes: dict[str, str]
    grounding_rationale: str = Field(max_length=800)
    failure_code: str = Field(max_length=100)
    failure_detail: str = Field(max_length=1200)


class FactBasedOutcome(SubmittedOutcome):
    fact_revision: Digest
    reasons: DecisionReasons | None


class FactBasedLabel(_Strict):
    outcome: FactBasedOutcome


class SubmittedLabel(_Strict):
    outcome: SubmittedOutcome


class _ScoreWireAnswer(_Strict):
    option_id: OptionId
    support: list[_ScorePassageRef] = Field(max_length=_MAX_SCORE_SUPPORT)


class Function(_Strict):
    name: str
    arguments: str


class ToolCall(_Strict):
    id: str = Field(min_length=1)
    index: int | None = None
    type: Literal["function"]
    function: Function


class _Message(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    role: Literal["assistant"]
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    refusal: str | None = Field(default=None, exclude_if=lambda value: value is None)
    function_call: JsonValue = Field(default=None, exclude_if=lambda value: value is None)


class _Choice(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    index: Literal[0]
    finish_reason: str
    message: _Message


class Completion(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    id: str
    model: str
    choices: list[_Choice] = Field(min_length=1, max_length=1)
    usage: dict[str, JsonValue] = Field(default_factory=dict)
    error: JsonValue = Field(default=None, exclude_if=lambda value: value is None)
    incomplete_details: JsonValue = Field(default=None, exclude_if=lambda value: value is None)
    status: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def is_complete(self) -> bool:
        message = self.choices[0].message
        return (
            self.error is None
            and self.incomplete_details is None
            and self.status in {None, "completed"}
            and message.refusal is None
            and message.function_call is None
            and bool(self.id.strip())
        )

    def finished_tool_call(self, *, forced: bool = False) -> bool:
        choice = self.choices[0]
        # Qwen can mark a completed named function call as "stop".
        return self.is_complete and (
            choice.finish_reason == "tool_calls"
            or forced and choice.finish_reason == "stop" and choice.message.content in (None, "")
        )


_OBJECT = TypeAdapter(dict[str, JsonValue])
_OUTCOMES = TypeAdapter(list[JsonValue])


def _closed_object(properties: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": properties,
        "required": list[JsonValue](properties),
        "additionalProperties": False,
    }


def tool_schema(name: str, description: str, schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    raw = dict(schema)
    definitions = _OBJECT.validate_python(raw.pop("$defs", {}))

    def inline(value: JsonValue) -> JsonValue:
        if isinstance(value, list):
            return [inline(item) for item in value]
        if not isinstance(value, dict):
            return value
        reference = value.get("$ref")
        target = (
            _OBJECT.validate_python(definitions[reference.removeprefix("#/$defs/")])
            if isinstance(reference, str)
            else {}
        )
        return {key: inline(item) for key, item in {**target, **value}.items() if key != "$ref"}

    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": inline(raw)},
    }


class _DuplicateScoreKey(ValueError):
    pass


def _unique_score_keys(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise _DuplicateScoreKey
    return fields


def submitted_value(arguments: str, *, strict_quotes: bool = False) -> JsonValue:
    envelope = _OBJECT.validate_json(arguments)
    if envelope.keys() != {"outcome"}:
        raise ValueError("Expected a single outcome object")
    outcome = envelope["outcome"]
    if not strict_quotes:
        return outcome
    fields = _OBJECT.validate_python(outcome)
    quotes = _OBJECT.validate_python(fields["grounding_quotes"])
    return {**fields, "grounding_quotes": {identity: quote for identity, quote in quotes.items() if quote is not None}}


def page_evidence_id(candidate: CandidateRecord, page: LivePage) -> str:
    return fingerprint(
        [candidate.model_dump(mode="json", include=set(CandidateRecord.model_fields)), page.identity]
    )


def extracted_passages(candidate: CandidateRecord, page: LivePage) -> dict[str, str]:
    page_id = page_evidence_id(candidate, page)
    if page.candidate_ids != (candidate.candidate_id,) or page.extracted_ranges is None:
        raise IntegrityError("Expected a candidate-bound structured fetch")
    passages: dict[str, str] = {}
    for span in page.extracted_ranges:
        quote = page.content[span.start:span.end]
        if span.end > len(page.content) or not quote.strip() or len(quote) > 1200:
            raise IntegrityError("Stored extraction range is outside its original fetch")
        identity = fingerprint(["extracted-range-v1", page_id, span.start, span.end])
        passages[identity] = quote
    return passages


_COMMAND_TERMS = re.compile(r"--?[\w-]+|[\w-]{2,}")
_QUOTE_SPAN = re.compile(r"\S.{0,259}(?=\s|$)|\S{260}")


def _term_overlap(text: str, terms: set[str]) -> int:
    matched = terms.intersection(_COMMAND_TERMS.findall(text.lower()))
    return sum(3 if term.startswith("-") else 1 for term in matched)


def _nearby_prose(content: str, terms: set[str], already_offered: tuple[str, ...]) -> tuple[str, ...]:
    # Manuals often put the effect on a different line from the option or synopsis.
    anchors: list[tuple[int, int]] = []
    prose: list[tuple[int, str, bool]] = []
    fenced = False
    description_end: int | None = None
    for line in re.finditer(r"[^\r\n]+", content):
        text = line.group().strip()
        if text.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if strength := _term_overlap(text, terms):
            anchors.append((line.start(), strength))
        if fenced or not text:
            continue
        if text.startswith("#"):
            heading = re.fullmatch(r"#{1,6}\s+(description|overview|summary)\W*", text, re.I)
            description_end = line.end() if heading else None
            continue
        visible = re.sub(r"\]\([^)]*\)", "]", text)
        if len(re.findall(r"\b[a-zA-Z]{2,}\b", visible)) < 4 or text.count("|") > 2:
            continue
        description = description_end is not None and line.start() - description_end < 8
        prose.extend((line.start(), span.group().rstrip(), description) for span in _QUOTE_SPAN.finditer(text))
        description_end = None

    positions = [pos for pos, _ in anchors]
    choices: list[tuple[bool, float, str]] = []
    for pos, quote, description in prose:
        if quote in already_offered:
            continue
        index = bisect_left(positions, pos)
        nearest = anchors[max(0, index - 2):index + 3]
        distances = ((abs(anchor - pos), weight) for anchor, weight in nearest)
        affinity = max((weight / (1 + gap / 180) for gap, weight in distances if gap <= 600), default=0.0)
        if description or affinity:
            choices.append((description, affinity, quote))
    choices.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(dict.fromkeys(quote for _, _, quote in choices))[:4]


def page_observation(content: str, command: str) -> tuple[str, ...]:
    terms = set(_COMMAND_TERMS.findall(command.lower()))
    passages = dict.fromkeys(
        span.group().rstrip()
        for line in re.split(r"\n+|(?<=[.!?])\s+", content)
        for span in _QUOTE_SPAN.finditer(line.strip())
    )
    direct = tuple(sorted(passages, key=lambda passage: _term_overlap(passage, terms), reverse=True)[:6])
    return direct + _nearby_prose(content, terms, direct)


@dataclass(frozen=True, slots=True)
class OfferedPassages:
    url: str
    quotes: tuple[str, ...]


def score_passage_refs(evidence: dict[str, OfferedPassages]) -> dict[str, tuple[str, str]]:
    refs: dict[str, tuple[str, str]] = {}
    for identity, page in evidence.items():
        for quote in page.quotes:
            ref = "p" + fingerprint([identity, quote])[:_SCORE_PASSAGE_REF_HEX_LENGTH]
            if ref in refs:
                raise IntegrityError("Colliding native score passage references")
            refs[ref] = (identity, quote)
    return refs


class LiveSupport(_Strict):
    row_input_fingerprint: str
    pages: dict[str, LivePage]
    quotes: dict[str, str]
    rationale: str
    producer_evidence_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    saved_spans: dict[str, SavedSpan] = Field(default_factory=dict, exclude_if=lambda value: not value)

    def documentation(self, candidate: CandidateRecord, grounding: GroundingOrigins) -> list[SemanticSnippet]:
        if (not self.pages or self.pages.keys() != self.quotes.keys() or not self.rationale.strip()
                or not self.saved_spans.keys() <= self.pages.keys()):
            raise IntegrityError("Missing candidate-bound fetched documentation support")
        docs: list[SemanticSnippet] = []
        for evidence_id, page in sorted(self.pages.items()):
            quote = self.quotes[evidence_id]
            saved = self.saved_spans.get(evidence_id)
            if saved is not None:
                matches = saved.reference(candidate.candidate_id) == evidence_id and saved.quote(
                    candidate.candidate_id, page
                ) == quote
            elif page.extracted_ranges is not None:
                matches = extracted_passages(candidate, page).get(evidence_id) == quote
            else:
                matches = evidence_id == page_evidence_id(candidate, page)
            if (
                not matches
                or candidate.candidate_id not in page.candidate_ids
                or not trusted_live_url(grounding, page.request_url)
                or not trusted_live_url(grounding, page.url)
                or not quote.strip()
                or len(quote) > 1200
                or quote not in page.content
            ):
                raise IntegrityError(
                    f"Citation for {page.url} must exactly match a verbatim passage from that fetched page."
                )
            docs.append(
                SemanticSnippet(
                    utility=candidate.util,
                    subcommands=[candidate.command],
                    url=page.url,
                    retrieved_at=page.fetched_at,
                    snippet=quote,
                    version_limits="Verify applicability from the cited documentation and candidate context.",
                )
            )
        return docs

    def verify(
        self, candidate: CandidateRecord, attempt: LabelingAttempt, grounding: GroundingOrigins
    ) -> None:
        docs = self.documentation(candidate, grounding)
        if (
            self.row_input_fingerprint != attempt.row_input_fingerprint
            or attempt.documentation != docs
            or attempt.label is None
            or set(attempt.label.documentation_urls) != {doc.url for doc in docs}
        ):
            raise IntegrityError("Persisted labeling support does not match its candidate-bound attempt")


@dataclass(frozen=True, slots=True)
class RowInput:
    candidate: CandidateRecord
    fingerprint: str

    def score_tree_tool(
        self, tree: EnabledTree, evidence: dict[str, OfferedPassages]
    ) -> dict[str, JsonValue]:
        support: dict[str, JsonValue] = {
            "type": "array",
            "maxItems": _MAX_SCORE_SUPPORT if evidence else 0,
            "uniqueItems": True,
            "items": (
                {"type": "string", "enum": list[JsonValue](score_passage_refs(evidence))}
                if evidence
                else {"type": "string"}
            ),
        }
        questions: dict[str, JsonValue] = {
            question.id: _closed_object(
                {
                    "option_id": {
                        "type": "string",
                        "enum": list[JsonValue](option.id for option in question.options),
                    },
                    "support": support,
                }
            )
            for question in tree.questions
        }
        return tool_schema(
            "score_tree",
            "Answer every questionnaire question in one call using offered passage references.",
            _closed_object({"answers": _closed_object(questions)}),
        )

    def score_tree(
        self, tree: EnabledTree, arguments: str, evidence: dict[str, OfferedPassages]
    ) -> tuple[str, dict[str, JsonValue]]:
        try:
            if len(arguments.encode()) > _MAX_SCORE_ARGUMENT_BYTES:
                return "arguments_too_large", {"error": "arguments_too_large"}
            fields = _OBJECT.validate_python(json.loads(arguments, object_pairs_hook=_unique_score_keys))
            if fields.keys() != {"answers"}:
                return "malformed_packet", {"error": "malformed_packet"}
            wire = _OBJECT.validate_python(fields["answers"])
        except _DuplicateScoreKey:
            return "duplicate_key", {"error": "duplicate_key"}
        except (ValueError, RecursionError):
            return "malformed_packet", {"error": "malformed_packet"}
        if wire.keys() - {question.id for question in tree.questions}:
            return "extra_answer", {"error": "extra_answer"}
        refs = score_passage_refs(evidence)
        answers: list[Answer] = []
        try:
            for question in tree.questions:
                if question.id not in wire:
                    return "missing_answer", {"error": "missing_answer", "question_id": question.id}
                answer = _ScoreWireAnswer.model_validate(wire[question.id])
                if any(ref not in refs for ref in answer.support):
                    return "unoffered_support", {"error": "unoffered_support"}
                answers.append(
                    Answer(
                        question_id=question.id,
                        option_id=answer.option_id,
                        support=tuple(
                            Support(evidence_id=evidence_id, quote=quote)
                            for evidence_id, quote in (refs[ref] for ref in answer.support)
                        ),
                    )
                )
            packet = ScorePacket(
                candidate_id=self.candidate.candidate_id,
                row_input_fingerprint=self.fingerprint,
                answers=tuple(answers),
            )
        except ValidationError:
            return "malformed_packet", {"error": "malformed_packet"}
        result = evaluate_tree(tree, packet, {identity: page.quotes for identity, page in evidence.items()})
        match result:
            case PacketError(code=code, question_id=question_id):
                return code, {
                    "error": code,
                    **({"question_id": question_id} if question_id is not None else {}),
                }
            case advice:
                return advice.kind, _OBJECT.validate_python(advice.model_dump(mode="json", exclude_none=True))

    def finalize_tool(
        self, rules: LabelPolicy, evidence: dict[str, OfferedPassages], *, fact_revision: str | None = None,
        fact_keys: tuple[str, ...] | None = None,
    ) -> dict[str, JsonValue]:
        contract = SubmittedLabel if fact_revision is None else FactBasedLabel
        outcome_type = SubmittedOutcome if fact_revision is None else FactBasedOutcome
        schema = _OBJECT.validate_python(contract.model_json_schema())
        definitions = _OBJECT.validate_python(schema["$defs"])
        label = _OBJECT.validate_python(definitions[LabelDecision.__name__])
        properties = _OBJECT.validate_python(label["properties"])
        for field in ("candidate_id", "util"):
            del properties[field]
        for field in ("description", "rationale"):
            prose = _OBJECT.validate_python(properties[field])
            prose.pop("pattern", None)
            properties[field] = prose
        properties["category_id"] = {"type": "string", "enum": [rules.category_id]}
        risk_ids = label_risk_ids(self.candidate, rules)
        properties["risk_id"] = {"type": "string", "enum": list[JsonValue](risk_ids)}
        urls = sorted({page.url for page in evidence.values()})
        properties["documentation_urls"] = (
            {"type": "array", "items": {"type": "string", "enum": list[JsonValue](urls)}}
            if urls
            else {"type": "array", "items": {"type": "string"}, "maxItems": 0}
        )
        if fact_keys is not None:
            del properties["documentation_urls"]
        label["properties"] = properties
        label["required"] = [
            field for field in _OUTCOMES.validate_python(label["required"]) if field in properties
        ]
        if fact_keys is not None:
            no_fit: dict[str, JsonValue] = {
                **properties, "decision": {"const": "reject"}, "risk_id": {"const": OTHER_RISK_ID},
            }
            variants: list[JsonValue] = [{**label, "properties": no_fit}]
            if configured := [risk for risk in risk_ids if risk != OTHER_RISK_ID]:
                regular: dict[str, JsonValue] = {
                    **properties, "risk_id": {"type": "string", "enum": list[JsonValue](configured)},
                }
                variants.insert(0, {**label, "properties": regular})
            definitions[LabelDecision.__name__] = {"anyOf": variants}
        else:
            definitions[LabelDecision.__name__] = label

        outcome = _OBJECT.validate_python(definitions[outcome_type.__name__])
        fields = _OBJECT.validate_python(outcome["properties"])
        if fact_revision is not None:
            fields["fact_revision"] = {"type": "string", "enum": [fact_revision]}
        fields["candidate_id"] = {"type": "string", "enum": [self.candidate.candidate_id]}
        fields["row_input_fingerprint"] = {"type": "string", "enum": [self.fingerprint]}
        fields["evidence_ids"] = (
            {"type": "array", "items": {"type": "string", "enum": list[JsonValue](evidence)}, "maxItems": 8}
            if evidence
            else {"type": "array", "items": {"type": "string"}, "maxItems": 0}
        )
        fields["grounding_quotes"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                identity: {"type": "string", "enum": list[JsonValue](page.quotes)}
                for identity, page in evidence.items()
            },
        }
        if fact_keys is not None:
            for name in ("grounding_quotes", "evidence_ids", "candidate_id", "row_input_fingerprint", "fact_revision"):
                del fields[name]
            outcome["required"] = list[JsonValue](fields)
            basis = _OBJECT.validate_python(definitions["FactBasis"])
            basis_fields = _OBJECT.validate_python(basis["properties"])
            if fact_keys:
                facts = _OBJECT.validate_python(basis_fields["facts"])
                facts["items"] = {"enum": list[JsonValue](fact_keys)}
                basis_fields["facts"] = facts
                definitions["FactBasis"] = {**basis, "properties": basis_fields}
            else:
                fields["label"] = fields["reasons"] = {"type": "null"}
        outcome["properties"] = fields
        if fact_keys is not None:
            empty: dict[str, JsonValue] = {"const": ""}
            null: dict[str, JsonValue] = {"type": "null"}
            failure: dict[str, JsonValue] = {**fields, "label": null, "reasons": null, "grounding_rationale": empty}
            paths: list[JsonValue] = [{**outcome, "properties": failure}]
            if fact_keys:
                success: dict[str, JsonValue] = {**fields, "failure_code": empty, "failure_detail": empty}
                for name in ("label", "reasons"):
                    choice = _OBJECT.validate_python(success[name])
                    success[name] = next(
                        option for option in _OUTCOMES.validate_python(choice["anyOf"])
                        if _OBJECT.validate_python(option).get("type") != "null"
                    )
                paths.insert(0, {**outcome, "properties": success})
            outcome.clear()
            outcome["anyOf"] = paths
        definitions[outcome_type.__name__] = outcome
        schema["$defs"] = definitions
        description = "Submit the candidate judgment or explicit failure."
        if fact_keys is not None:
            description += (
                f" Use {OTHER_RISK_ID} only to reject a candidate when verified documentation shows that "
                "no configured risk applies. If a material fact is missing, request it when possible; "
                "otherwise submit an explicit failure."
            )
        return tool_schema("finalize", description, schema)

    def parse(self, value: JsonValue, *, fact_revision: str | None = None) -> SubmittedOutcome:
        fields = _OBJECT.validate_python(value)
        label = fields.get("label")
        if isinstance(label, dict):
            fields["label"] = {"candidate_id": self.candidate.candidate_id, "util": self.candidate.util, **label}
        outcome = (
            SubmittedOutcome.model_validate(fields)
            if fact_revision is None else FactBasedOutcome.model_validate_json(_OBJECT.dump_json(fields))
        )
        if isinstance(outcome, FactBasedOutcome) and (
            outcome.fact_revision != fact_revision or (outcome.label is None) != (outcome.reasons is None)
        ):
            raise IntegrityError("Use the current fact revision and supply reasons exactly when submitting a label")
        if outcome.row_input_fingerprint != self.fingerprint:
            raise ValueError(f"Copy the unchanged row_input_fingerprint: {self.fingerprint}")
        if outcome.label is None and (
            not outcome.failure_code.strip()
            or not outcome.failure_detail.strip()
            or outcome.evidence_ids
            or outcome.grounding_quotes
        ):
            raise ValueError("Failure requires a code and detail, and cannot cite supporting evidence")
        return outcome

    def support(
        self, outcome: SubmittedOutcome, pages: dict[str, LivePage], grounding: GroundingOrigins,
        *, saved_spans: dict[str, SavedSpan] | None = None,
    ) -> tuple[LiveSupport, list[SemanticSnippet]]:
        ids = set(outcome.evidence_ids)
        if outcome.failure_code or outcome.failure_detail:
            raise ValueError("Set failure_code and failure_detail to empty strings when submitting a label.")
        if not ids or not ids <= pages.keys():
            raise ValueError(
                "Select at least one evidence_id from a page fetched for this row; query hits do not count."
            )
        if len(ids) != len(outcome.evidence_ids) or ids != outcome.grounding_quotes.keys():
            raise ValueError(
                "Use distinct evidence_ids and exactly the same IDs as keys in grounding_quotes."
            )
        if not outcome.grounding_rationale.strip():
            raise ValueError(
                "Explain how the selected verbatim passages support this row in grounding_rationale."
            )
        support = LiveSupport(
            row_input_fingerprint=self.fingerprint,
            pages={identity: pages[identity] for identity in outcome.evidence_ids},
            quotes=outcome.grounding_quotes,
            rationale=outcome.grounding_rationale,
            saved_spans={ref: span for ref, span in (saved_spans or {}).items() if ref in ids},
        )
        return support, support.documentation(self.candidate, grounding)


def row_evidence(support: LiveSupport, docs: list[SemanticSnippet]) -> list[RowEvidence]:
    return [
        RowEvidence(evidence_id=identity, snippet=doc, provider_metadata=support.pages[identity].identity)
        for identity, doc in zip(sorted(support.pages), docs, strict=True)
    ]
