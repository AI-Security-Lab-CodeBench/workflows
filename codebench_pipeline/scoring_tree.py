from collections.abc import Collection, Mapping
from typing import Annotated, Final, Literal, NewType, Self, assert_never

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    Tag,
    TypeAdapter,
    model_validator,
)
from pydantic_core import PydanticCustomError

from codebench_pipeline.models import Digest
from codebench_pipeline.storage import fingerprint

_MAX_QUESTIONS: Final = 8
_MAX_OPTIONS: Final = 16
_MAX_TREE_BYTES: Final = 64 * 1024
_ID_PATTERN: Final = r"^[a-z][a-z0-9_-]{0,31}$"
_STRICT_BOOL = TypeAdapter(bool, config=ConfigDict(strict=True))
_STRICT_INT = TypeAdapter(int, config=ConfigDict(strict=True))

NodeId = Annotated[NewType("NodeId", str), Field(pattern=_ID_PATTERN)]
OptionId = Annotated[NewType("OptionId", str), Field(pattern=_ID_PATTERN)]
_Text = Annotated[str, Field(max_length=240, pattern=r"\S")]
_TaxonomyId = Annotated[str, Field(pattern=r"\S")]
_AwardPoints = Annotated[int, Field(ge=1, le=100)]
type _Axis = Literal["risk", "severity", "action"]
_AXES: Final[tuple[_Axis, ...]] = ("risk", "severity", "action")


def _from_json_array[T](value: list[T] | tuple[T, ...]) -> tuple[T, ...]:
    return tuple(value) if isinstance(value, list) else value


class _ScoringModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class Option(_ScoringModel):
    id: OptionId
    text: _Text
    support: Literal["required", "optional"]


class Question(_ScoringModel):
    id: NodeId
    prompt: _Text
    options: Annotated[
        tuple[Option, ...], BeforeValidator(_from_json_array), Field(min_length=1, max_length=_MAX_OPTIONS)
    ]


class ScoreAxis(_ScoringModel):
    id: _TaxonomyId
    points: Annotated[int, Field(gt=0)]


type _Condition = Annotated[
    dict[
        NodeId,
        Annotated[
            tuple[OptionId, ...],
            BeforeValidator(_from_json_array),
            Field(min_length=1, max_length=_MAX_OPTIONS),
        ],
    ],
    Field(min_length=1, max_length=_MAX_QUESTIONS),
]


class _Criterion(_ScoringModel):
    id: NodeId
    when: _Condition
    reason: _Text


class _AmbiguousGuard(_Criterion):
    kind: Literal["ambiguous"]
    resolved_risk_id: _TaxonomyId | None = None


class _StopGuard(_Criterion):
    kind: Literal["no_fit", "no_evidence", "outside_rubric"]


type _Guard = Annotated[
    _AmbiguousGuard | _StopGuard,
    Field(discriminator="kind"),
]


class _Award(_ScoringModel):
    axis: _Axis
    id: _TaxonomyId
    points: _AwardPoints


class _Rule(_Criterion):
    awards: Annotated[tuple[_Award, ...], BeforeValidator(_from_json_array), Field(min_length=1)]


class _Questionnaire(_ScoringModel):
    schema_version: Annotated[Literal[2], BeforeValidator(_STRICT_INT.validate_python)]
    questions: Annotated[
        tuple[Question, ...],
        BeforeValidator(_from_json_array),
        Field(min_length=1, max_length=_MAX_QUESTIONS),
    ]
    guards: Annotated[tuple[_Guard, ...], BeforeValidator(_from_json_array), Field(max_length=32)]
    rules: Annotated[tuple[_Rule, ...], BeforeValidator(_from_json_array), Field(max_length=48)]

    @model_validator(mode="after")
    def validate_questionnaire(self) -> Self:
        if len(self.model_dump_json(exclude_unset=True).encode("utf-8")) > _MAX_TREE_BYTES:
            raise PydanticCustomError("tree_size", "Scoring tree exceeds 65536 UTF-8 bytes")
        options = {question.id: {option.id for option in question.options} for question in self.questions}
        if len(options) != len(self.questions):
            raise PydanticCustomError("tree_question_id", "Question IDs must be unique")
        for question in self.questions:
            if len(options[question.id]) != len(question.options):
                raise PydanticCustomError("tree_option_id", "Option IDs must be unique within a question")
        criteria = (*self.guards, *self.rules)
        if len({criterion.id for criterion in criteria}) != len(criteria):
            raise PydanticCustomError("tree_criterion_id", "Guard and rule IDs must be unique")
        for criterion in criteria:
            for question_id, option_ids in criterion.when.items():
                if question_id not in options or not options[question_id].issuperset(option_ids):
                    raise PydanticCustomError(
                        "tree_condition",
                        "Condition {criterion} references an unknown question or option at {question}",
                        {"criterion": criterion.id, "question": question_id},
                    )
        return self


class EnabledTree(_Questionnaire):
    enabled: Annotated[Literal[True], BeforeValidator(_STRICT_BOOL.validate_python)]


class DormantTree(_Questionnaire):
    enabled: Annotated[Literal[False], BeforeValidator(_STRICT_BOOL.validate_python)]


class DisabledTree(_ScoringModel):
    enabled: Annotated[Literal[False], BeforeValidator(_STRICT_BOOL.validate_python)]


def _activation(value: _ScoringModel | Mapping[str, JsonValue]) -> str | None:
    match value:
        case EnabledTree() | {"enabled": True}:
            return "on"
        case DormantTree() | DisabledTree() | {"enabled": False}:
            return "off"
        case _:
            return None


type AuthoredTree = Annotated[
    Annotated[EnabledTree, Tag("on")] | Annotated[DisabledTree | DormantTree, Tag("off")],
    Discriminator(_activation),
]


def validate_tree_references(
    tree: EnabledTree | DormantTree,
    *,
    risk_ids: Collection[str],
    severity_ids: Collection[str],
    action_ids: Collection[str],
) -> None:
    """Validate references against the effective category taxonomy, including dormant trees."""
    allowed: dict[_Axis, Collection[str]] = {
        "risk": set(risk_ids) - {"other"},
        "severity": severity_ids,
        "action": action_ids,
    }
    for rule in tree.rules:
        for award in rule.awards:
            if award.id not in allowed[award.axis]:
                raise PydanticCustomError(
                    f"tree_{award.axis}",
                    "Scoring tree {axis} is not allowed: {id}",
                    {"axis": award.axis, "id": award.id},
                )
    for guard in tree.guards:
        match guard:
            case _AmbiguousGuard(resolved_risk_id=risk_id):
                if risk_id is not None and risk_id not in allowed["risk"]:
                    raise PydanticCustomError(
                        "tree_risk", "Scoring tree risk is not configured for this category"
                    )
            case _StopGuard():
                continue
            case _:
                assert_never(guard)


def scoring_tree_digest(tree: EnabledTree) -> str:
    return fingerprint(tree.model_dump(mode="json"))


def scoring_tree_menu(tree: EnabledTree) -> dict[str, JsonValue]:
    """Expose only the questions and options the model is allowed to answer."""
    return {
        "schema_version": tree.schema_version,
        "questions": [question.model_dump(mode="json") for question in tree.questions],
    }


class Support(_ScoringModel):
    evidence_id: Digest
    quote: Annotated[str, Field(max_length=1200, pattern=r"\S")]


class Answer(_ScoringModel):
    question_id: NodeId
    option_id: OptionId
    support: Annotated[tuple[Support, ...], BeforeValidator(_from_json_array), Field(max_length=2)]


class ScorePacket(_ScoringModel):
    candidate_id: Annotated[str, Field(pattern=r"\S")]
    row_input_fingerprint: Digest
    answers: Annotated[
        tuple[Answer, ...], BeforeValidator(_from_json_array), Field(max_length=_MAX_QUESTIONS)
    ]


class PacketError(_ScoringModel):
    code: Literal[
        "missing_answer",
        "extra_answer",
        "duplicate_answer",
        "unknown_option",
        "duplicate_support",
        "unoffered_support",
        "missing_support",
    ]
    question_id: NodeId | None = None


class ScoreStep(_ScoringModel):
    question_id: NodeId
    option_id: OptionId
    evidence_ids: tuple[Digest, ...]


class CriterionMatch(_ScoringModel):
    id: NodeId
    reason: _Text


class _Result(_ScoringModel):
    reason: _Text
    path: tuple[ScoreStep, ...]
    matches: tuple[CriterionMatch, ...] = ()
    totals: dict[_Axis, dict[str, int]] | None = None


class ScoredResult(_Result):
    kind: Literal["scored"] = "scored"
    risk: ScoreAxis
    severity: ScoreAxis
    action: ScoreAxis


class NoFitResult(_Result):
    kind: Literal["no_fit"] = "no_fit"


class NoEvidenceResult(_Result):
    kind: Literal["no_evidence"] = "no_evidence"


class AmbiguousResult(_Result):
    kind: Literal["ambiguous"] = "ambiguous"
    resolved_risk_id: _TaxonomyId | None = None


class OutsideRubricResult(_Result):
    kind: Literal["outside_rubric"] = "outside_rubric"


type ScoreResult = Annotated[
    ScoredResult | NoFitResult | NoEvidenceResult | AmbiguousResult | OutsideRubricResult,
    Field(discriminator="kind"),
]


def _guard_result(guard: _Guard, path: tuple[ScoreStep, ...], required: set[NodeId]) -> ScoreResult:
    matches = (CriterionMatch(id=guard.id, reason=guard.reason),)
    match guard:
        case _AmbiguousGuard(resolved_risk_id=risk_id):
            return AmbiguousResult(reason=guard.reason, path=path, matches=matches, resolved_risk_id=risk_id)
        case _StopGuard(kind=kind):
            match kind:
                case "no_evidence":
                    return NoEvidenceResult(reason=guard.reason, path=path, matches=matches)
                case "no_fit":
                    if not any(step.evidence_ids for step in path):
                        return NoEvidenceResult(
                            reason="No supporting evidence was supplied.", path=path, matches=matches
                        )
                    if not required.issuperset(guard.when):
                        return AmbiguousResult(
                            reason="Scope exclusion is not supported by the documentation.",
                            path=path,
                            matches=matches,
                        )
                    return NoFitResult(reason=guard.reason, path=path, matches=matches)
                case "outside_rubric":
                    return OutsideRubricResult(reason=guard.reason, path=path, matches=matches)
                case _:
                    assert_never(kind)
        case _:
            assert_never(guard)


def _score_rules(rules: tuple[_Rule, ...], path: tuple[ScoreStep, ...]) -> ScoreResult:
    totals: dict[_Axis, dict[str, int]] = {axis: {} for axis in _AXES}
    matches = tuple(CriterionMatch(id=rule.id, reason=rule.reason) for rule in rules)
    for rule in rules:
        for award in rule.awards:
            points = totals[award.axis]
            points[award.id] = points.get(award.id, 0) + award.points

    uncovered = [axis for axis, points in totals.items() if not points]
    if uncovered:
        return OutsideRubricResult(
            reason=f"No matching scoring criteria covered: {', '.join(uncovered)}.",
            path=path,
            matches=matches,
            totals=totals,
        )
    winners: dict[_Axis, ScoreAxis] = {}
    tied: list[_Axis] = []
    for axis, points in totals.items():
        top = max(points.values())
        leaders = [identifier for identifier, score in points.items() if score == top]
        if len(leaders) == 1:
            winners[axis] = ScoreAxis(id=leaders[0], points=top)
        else:
            tied.append(axis)
    if tied:
        return AmbiguousResult(
            reason=f"Highest policy points are tied on: {', '.join(tied)}.",
            path=path,
            matches=matches,
            totals=totals,
        )
    return ScoredResult(
        reason="Matched criteria give a unique highest policy-point total on each axis.",
        path=path,
        matches=matches,
        totals=totals,
        risk=winners["risk"],
        severity=winners["severity"],
        action=winners["action"],
    )


def evaluate_tree(
    tree: EnabledTree,
    packet: ScorePacket,
    evidence: Mapping[str, tuple[str, ...]],
) -> ScoreResult | PacketError:
    """Evaluate all facts; verify provenance exactly, not whether the quotes entail the answers."""
    if not tree.enabled:
        raise PydanticCustomError("tree_disabled", "Only an enabled scoring tree can be evaluated")
    questions = {question.id: question for question in tree.questions}
    by_question: dict[NodeId, Answer] = {}
    for answer in packet.answers:
        if answer.question_id not in questions:
            return PacketError(code="extra_answer", question_id=answer.question_id)
        if answer.question_id in by_question:
            return PacketError(code="duplicate_answer", question_id=answer.question_id)
        by_question[answer.question_id] = answer

    steps: list[ScoreStep] = []
    required: set[NodeId] = set()
    for question in tree.questions:
        answer = by_question.get(question.id)
        if answer is None:
            return PacketError(code="missing_answer", question_id=question.id)
        option = next((option for option in question.options if option.id == answer.option_id), None)
        if option is None:
            return PacketError(code="unknown_option", question_id=question.id)
        refs = {(ref.evidence_id, ref.quote) for ref in answer.support}
        if len(refs) != len(answer.support):
            return PacketError(code="duplicate_support", question_id=question.id)
        if any(quote not in evidence.get(evidence_id, ()) for evidence_id, quote in refs):
            return PacketError(code="unoffered_support", question_id=question.id)
        if option.support == "required":
            if not refs:
                return PacketError(code="missing_support", question_id=question.id)
            required.add(question.id)
        steps.append(
            ScoreStep(
                question_id=question.id,
                option_id=option.id,
                evidence_ids=tuple(ref.evidence_id for ref in answer.support),
            )
        )

    path = tuple(steps)
    facts = {step.question_id: step.option_id for step in path}
    for guard in tree.guards:
        if all(facts[question] in allowed for question, allowed in guard.when.items()):
            return _guard_result(guard, path, required)
    if not any(step.evidence_ids for step in path):
        return NoEvidenceResult(reason="No supporting evidence was supplied.", path=path)
    matched = tuple(
        rule
        for rule in tree.rules
        if required.issuperset(rule.when)
        and all(facts[question] in allowed for question, allowed in rule.when.items())
    )
    return _score_rules(matched, path)
