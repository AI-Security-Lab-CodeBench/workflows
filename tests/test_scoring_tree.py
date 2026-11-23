import json
from itertools import permutations
from typing import NamedTuple

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from codebench_pipeline.scoring_tree import (
    AuthoredTree,
    DisabledTree,
    DormantTree,
    EnabledTree,
    PacketError,
    ScorePacket,
    evaluate_tree,
    scoring_tree_digest,
    scoring_tree_menu,
    validate_tree_references,
)

OFFERED = "a" * 64
FOREIGN = "b" * 64
PASSAGE = "This operation affects the selected item."
SECOND_PASSAGE = "The affected items are listed individually."
EVIDENCE = {OFFERED: (PASSAGE,), FOREIGN: (SECOND_PASSAGE,)}
AUTHORED: TypeAdapter[AuthoredTree] = TypeAdapter(AuthoredTree)


def option(
    identifier: str, support: str = "required", *, text: str = "Observed fact"
) -> dict[str, JsonValue]:
    return {"id": identifier, "text": text, "support": support}


def question(identifier: str, *options: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"id": identifier, "prompt": "Which fact applies?", "options": list[JsonValue](options)}


def guard(identifier: str, kind: str, **when: list[JsonValue]) -> dict[str, JsonValue]:
    return {"id": identifier, "kind": kind, "when": dict[str, JsonValue](when), "reason": f"Why {identifier}"}


def rule(identifier: str, when: dict[str, JsonValue], *awards: tuple[str, str, int]) -> dict[str, JsonValue]:
    return {
        "id": identifier,
        "when": when,
        "reason": f"Why {identifier}",
        "awards": [{"axis": axis, "id": key, "points": points} for axis, key, points in awards],
    }


def authored(**overrides: JsonValue) -> dict[str, JsonValue]:
    return {
        "enabled": True,
        "schema_version": 2,
        "questions": [
            question("effect", option("present"), option("excluded"), option("unknown", "optional")),
            question("scope", option("selected"), option("global"), option("unknown", "optional")),
            question("docs", option("full"), option("partial"), option("absent", "optional")),
        ],
        "guards": [
            guard("none", "no_evidence", docs=["absent"]),
            guard("contradiction", "ambiguous", effect=["excluded"], scope=["global"]),
            guard("incomplete", "ambiguous", effect=["excluded"], docs=["partial"]),
            guard("exclusion", "no_fit", effect=["excluded"], docs=["full"]),
            guard("unsupported_scope", "outside_rubric", scope=["global"]),
        ],
        "rules": [
            rule("effect", {"effect": ["present", "excluded"]}, ("risk", "family.1", 70)),
            rule("extent", {"scope": ["selected"]}, ("risk", "family.1", 65), ("risk", "family.2", 100)),
            rule("handling", {"docs": ["full", "partial"]}, ("severity", "low", 40)),
            rule("response", {"scope": ["selected"]}, ("action", "ask", 30)),
        ],
        **overrides,
    }


@pytest.fixture
def tree() -> EnabledTree:
    return EnabledTree.model_validate(authored())


class Fact(NamedTuple):
    question: str
    option: str
    refs: tuple[tuple[str, str], ...] = ((OFFERED, PASSAGE),)


def packet(*facts: Fact) -> ScorePacket:
    return ScorePacket.model_validate(
        {
            "candidate_id": "candidate",
            "row_input_fingerprint": "c" * 64,
            "answers": [
                {
                    "question_id": question_id,
                    "option_id": option_id,
                    "support": [{"evidence_id": identity, "quote": quote} for identity, quote in refs],
                }
                for question_id, option_id, refs in facts
            ],
        }
    )


def facts(effect: str = "present", scope: str = "selected", docs: str = "full") -> tuple[Fact, ...]:
    return (
        Fact("effect", effect, () if effect == "unknown" else ((OFFERED, PASSAGE),)),
        Fact("scope", scope, () if scope == "unknown" else ((OFFERED, PASSAGE),)),
        Fact("docs", docs, () if docs == "absent" else ((FOREIGN, SECOND_PASSAGE),)),
    )


def test_all_answer_orders_sum_independent_axes_and_audit_actual_evidence(tree: EnabledTree) -> None:
    for permutation in permutations(facts()):
        result = evaluate_tree(tree, packet(*permutation), EVIDENCE)

        assert not isinstance(result, PacketError)
        assert result.kind == "scored"
        assert (result.risk.id, result.risk.points) == ("family.1", 135)
        assert (result.severity.id, result.severity.points) == ("low", 40)
        assert (result.action.id, result.action.points) == ("ask", 30)
        assert [(match.id, match.reason) for match in result.matches] == [
            ("effect", "Why effect"),
            ("extent", "Why extent"),
            ("handling", "Why handling"),
            ("response", "Why response"),
        ]
        assert [(step.question_id, step.option_id, step.evidence_ids) for step in result.path] == [
            ("effect", "present", (OFFERED,)),
            ("scope", "selected", (OFFERED,)),
            ("docs", "full", (FOREIGN,)),
        ]


@pytest.mark.parametrize(
    "effect,scope,docs,kind,winner",
    [
        ("excluded", "global", "absent", "no_evidence", "none"),
        ("excluded", "global", "full", "ambiguous", "contradiction"),
        ("excluded", "selected", "partial", "ambiguous", "incomplete"),
        ("excluded", "selected", "full", "no_fit", "exclusion"),
        ("present", "global", "full", "outside_rubric", "unsupported_scope"),
    ],
)
def test_authored_guards_precede_points_and_each_other(
    tree: EnabledTree, effect: str, scope: str, docs: str, kind: str, winner: str
) -> None:
    result = evaluate_tree(tree, packet(*facts(effect, scope, docs)), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert (result.kind, result.reason) == (kind, f"Why {winner}")
    assert [match.id for match in result.matches] == [winner]
    assert len(result.path) == 3
    assert {"risk", "severity", "action"}.isdisjoint(result.model_dump())


def test_guard_precedence_uses_authored_order_not_kind_priority() -> None:
    guards: list[JsonValue] = [
        guard("explicit_outside", "outside_rubric", effect=["excluded"], docs=["full"]),
        guard("exclusion", "no_fit", docs=["full"], effect=["excluded"]),
    ]
    submitted = packet(*reversed(facts(effect="excluded")))

    for order, expected in ((guards, "outside_rubric"), (list(reversed(guards)), "no_fit")):
        tree = EnabledTree.model_validate(authored(guards=order))
        result = evaluate_tree(tree, submitted, EVIDENCE)

        assert not isinstance(result, PacketError)
        assert result.kind == expected


@pytest.mark.parametrize(
    "condition,answers",
    [
        ({"docs": ["absent"]}, facts(docs="absent")),
        ({"effect": ["excluded"], "docs": ["absent"]}, facts(effect="excluded", docs="absent")),
    ],
)
def test_no_fit_cannot_use_an_optional_unknown_as_proof(
    condition: dict[str, list[JsonValue]], answers: tuple[Fact, ...]
) -> None:
    tree = EnabledTree.model_validate(authored(guards=[guard("unsafe", "no_fit", **condition)]))

    result = evaluate_tree(tree, packet(*answers), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "ambiguous"
    assert [match.id for match in result.matches] == ["unsafe"]


def test_no_fit_requires_a_positive_fact_in_its_own_conditions() -> None:
    tree = EnabledTree.model_validate(authored(guards=[guard("unsafe", "no_fit", docs=["absent"])]))
    submitted = packet(*facts()[:2], Fact("docs", "absent", ((FOREIGN, SECOND_PASSAGE),)))

    result = evaluate_tree(tree, submitted, EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "ambiguous"


def test_no_evidence_abstains_even_if_rules_match_unknowns() -> None:
    rules: list[JsonValue] = [
        rule(
            "bad_default",
            {"effect": ["unknown"]},
            ("risk", "family.1", 100),
            ("severity", "low", 100),
            ("action", "ask", 100),
        ),
    ]
    tree = EnabledTree.model_validate(authored(guards=[], rules=rules))

    result = evaluate_tree(tree, packet(*facts("unknown", "unknown", "absent")), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "no_evidence"
    assert result.matches == ()

    submitted = packet(Fact("effect", "unknown", ((FOREIGN, SECOND_PASSAGE),)), *facts()[1:])
    with_other_evidence = evaluate_tree(tree, submitted, EVIDENCE)
    assert not isinstance(with_other_evidence, PacketError)
    assert with_other_evidence.kind == "outside_rubric"
    assert with_other_evidence.matches == ()


@pytest.mark.parametrize("answers,matched", [(facts(scope="unknown"), ("effect", "handling")), (facts(), ())])
def test_uncovered_axes_and_unmatched_rubrics_abstain(
    answers: tuple[Fact, ...], matched: tuple[str, ...]
) -> None:
    raw = (
        authored()
        if matched
        else authored(
            rules=[
                rule(
                    "different_facts",
                    {"effect": ["present"], "scope": ["global"]},
                    ("risk", "family.1", 1),
                    ("severity", "low", 1),
                    ("action", "ask", 1),
                ),
            ]
        )
    )
    tree = EnabledTree.model_validate(raw)

    result = evaluate_tree(tree, packet(*answers), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "outside_rubric"
    assert tuple(match.id for match in result.matches) == matched
    assert {"risk", "severity", "action"}.isdisjoint(result.model_dump())


def test_tied_axis_abstains_despite_unique_winners_on_other_axes(tree: EnabledTree) -> None:
    rules: list[JsonValue] = [
        *(item.model_dump(mode="json") for item in tree.rules),
        rule("extra", {"docs": ["full"]}, ("risk", "family.2", 35)),
    ]
    tied = EnabledTree.model_validate(authored(rules=rules))

    result = evaluate_tree(tied, packet(*facts()), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "ambiguous"
    assert result.resolved_risk_id is None
    assert result.totals is not None
    assert result.totals["risk"] == {"family.1": 135, "family.2": 135}
    assert {match.id for match in result.matches} == {"effect", "extent", "handling", "response", "extra"}
    assert {"risk", "severity", "action"}.isdisjoint(result.model_dump())


@pytest.mark.parametrize(
    "answers,code,question_id",
    [
        ((), "missing_answer", "effect"),
        (facts()[:-1], "missing_answer", "docs"),
        ((Fact("docs", "absent", ()),), "missing_answer", "effect"),
        ((*facts(), Fact("foreign", "unknown")), "extra_answer", "foreign"),
        ((*facts(), Fact("effect", "excluded")), "duplicate_answer", "effect"),
        ((Fact("effect", "full"), *facts()[1:]), "unknown_option", "effect"),
        ((Fact("effect", "excluded", ()), *facts()[1:]), "missing_support", "effect"),
    ],
)
def test_invalid_fact_table_cannot_become_an_abstention(
    tree: EnabledTree, answers: tuple[Fact, ...], code: str, question_id: str
) -> None:
    result = evaluate_tree(tree, packet(*answers), EVIDENCE)

    assert isinstance(result, PacketError)
    assert (result.code, result.question_id) == (code, question_id)


@pytest.mark.parametrize(
    "refs,code",
    [
        (((OFFERED, PASSAGE[:-1]),), "unoffered_support"),
        (((OFFERED, PASSAGE + " "),), "unoffered_support"),
        (((OFFERED, PASSAGE.lower()),), "unoffered_support"),
        (((FOREIGN, PASSAGE),), "unoffered_support"),
        (((OFFERED, PASSAGE), (OFFERED, PASSAGE)), "duplicate_support"),
        (((OFFERED, PASSAGE), (OFFERED, "Fetched but not offered.")), "unoffered_support"),
    ],
)
@pytest.mark.parametrize("choice", ["excluded", "unknown"])
def test_unoffered_or_duplicate_support_is_rejected_even_for_optional_choices(
    tree: EnabledTree, refs: tuple[tuple[str, str], ...], code: str, choice: str
) -> None:
    result = evaluate_tree(tree, packet(Fact("effect", choice, refs), *facts()[1:]), EVIDENCE)

    assert isinstance(result, PacketError)
    assert (result.code, result.question_id) == (code, "effect")


def test_distinct_passages_can_share_an_evidence_id_without_echoing_quotes(tree: EnabledTree) -> None:
    refs = ((OFFERED, PASSAGE), (OFFERED, SECOND_PASSAGE))
    result = evaluate_tree(
        tree,
        packet(Fact("effect", "excluded", refs), *facts()[1:]),
        {**EVIDENCE, OFFERED: (PASSAGE, SECOND_PASSAGE)},
    )

    assert not isinstance(result, PacketError)
    assert result.kind == "no_fit"
    assert result.path[0].evidence_ids == (OFFERED, OFFERED)
    assert PASSAGE not in result.model_dump_json()
    assert SECOND_PASSAGE not in result.model_dump_json()


def test_dormant_definition_validates_and_activates_without_content_edits() -> None:
    dormant = AUTHORED.validate_python(authored(enabled=False))
    enabled = AUTHORED.validate_json(json.dumps(authored()))

    assert isinstance(dormant, DormantTree)
    assert isinstance(enabled, EnabledTree)
    assert dormant.model_dump(exclude={"enabled"}) == enabled.model_dump(exclude={"enabled"})
    assert isinstance(AUTHORED.validate_python({"enabled": False}), DisabledTree)


@pytest.mark.parametrize(
    "raw",
    [
        authored(enabled=1),
        authored(enabled=0),
        authored(enabled="true"),
        authored(extra=False),
        authored(schema_version=True),
        authored(schema_version=2.0),
        {"enabled": True, "schema_version": 1, "root": "root", "nodes": []},
        {"enabled": False, "schema_version": 1, "root": "root", "nodes": []},
        {"enabled": False, "legacy": "ignored"},
        {"enabled": False, "questions": None},
    ],
)
def test_rejects_coercion_legacy_and_unchecked_disabled_fields(raw: dict[str, JsonValue]) -> None:
    with pytest.raises(ValidationError):
        AUTHORED.validate_python(raw)


@pytest.mark.parametrize(
    "overrides,code",
    [
        ({"questions": []}, "too_short"),
        ({"questions": [question("dup", option("yes"))] * 2}, "tree_question_id"),
        ({"questions": [question("q", option("dup"), option("dup"))]}, "tree_option_id"),
        ({"guards": [guard("effect", "ambiguous", effect=["present"])]}, "tree_criterion_id"),
        ({"guards": [guard("typo", "ambiguous", foreign=["present"])]}, "tree_condition"),
        ({"guards": [guard("typo", "no_evidence", scope=["present"])]}, "tree_condition"),
        ({"rules": [rule("typo", {"foreign": ["present"]}, ("risk", "family.1", 1))]}, "tree_condition"),
        ({"rules": [rule("typo", {"scope": ["present"]}, ("risk", "family.1", 1))]}, "tree_condition"),
        ({"rules": [rule("empty", {"scope": []}, ("risk", "family.1", 1))]}, "too_short"),
        ({"rules": [rule("empty", {"scope": ["global"]})]}, "too_short"),
        ({"guards": [guard("empty", "ambiguous")]}, "too_short"),
    ],
)
def test_conditions_and_ids_are_checked_even_when_dormant(overrides: dict[str, JsonValue], code: str) -> None:
    with pytest.raises(ValidationError, match=code):
        AUTHORED.validate_python(authored(enabled=False, **overrides))


@pytest.mark.parametrize("identifier", ["ROOT", "x" * 33, "rööt", "root\n"])
def test_rejects_malformed_ids(identifier: str) -> None:
    with pytest.raises(ValidationError, match=r"questions\.0\.id"):
        EnabledTree.model_validate(authored(questions=[question(identifier, option("valid"))]))


@pytest.mark.parametrize(
    "content,field",
    [
        ({"prompt": "\t\u2003"}, "prompt"),
        ({"prompt": "x" * 241}, "prompt"),
        ({"options": [option("x", text=" ")]}, "text"),
        ({"options": [option("x", "maybe")]}, "support"),
        ({"options": []}, "options"),
    ],
)
def test_bounds_question_content(content: dict[str, JsonValue], field: str) -> None:
    raw = {**question("effect", option("present")), **content}
    with pytest.raises(ValidationError, match=field):
        EnabledTree.model_validate(authored(questions=[raw]))


@pytest.mark.parametrize("points", [-1, 0, 101, 10.0, True, "10"])
def test_awards_require_positive_bounded_integers(points: JsonValue) -> None:
    item: dict[str, JsonValue] = {
        **rule("bad", {"effect": ["present"]}),
        "awards": [{"axis": "risk", "id": "family.1", "points": points}],
    }

    with pytest.raises(ValidationError, match=r"awards\.0\.points"):
        EnabledTree.model_validate(authored(rules=[item]))


def config_limits(questions: int, options: int, guards: int, rules: int) -> dict[str, JsonValue]:
    return authored(
        questions=[question(f"q{i}", *(option(f"o{j}") for j in range(options))) for i in range(questions)],
        guards=[guard(f"g{i}", "ambiguous", q0=["o1"]) for i in range(guards)],
        rules=[
            rule(
                f"r{i}", {"q0": ["o0"]}, ("risk", "family.1", 1), ("severity", "low", 1), ("action", "ask", 1)
            )
            for i in range(rules)
        ],
    )


@pytest.mark.parametrize("limits", [(9, 16, 32, 48), (8, 17, 32, 48), (8, 16, 33, 48), (8, 16, 32, 49)])
def test_rejects_each_over_limit_config_collection(limits: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValidationError, match="too_long"):
        EnabledTree.model_validate(config_limits(*limits))


def test_max_question_option_guard_and_rule_counts_still_score() -> None:
    tree = EnabledTree.model_validate(config_limits(8, 16, 32, 48))

    result = evaluate_tree(tree, packet(*(Fact(f"q{i}", "o0") for i in range(8))), EVIDENCE)

    assert not isinstance(result, PacketError)
    assert result.kind == "scored"
    assert (result.risk.points, result.severity.points, result.action.points) == (48, 48, 48)


def test_serialized_tree_budget_counts_utf8_bytes_not_code_points() -> None:
    def with_text(text: str) -> dict[str, JsonValue]:
        return authored(
            questions=[question(f"q{i}", *(option(f"o{j}", text=text) for j in range(16))) for i in range(8)],
            guards=[],
            rules=[],
        )

    EnabledTree.model_validate(with_text("x" * 240))
    with pytest.raises(ValidationError, match="tree_size"):
        EnabledTree.model_validate(with_text("😀" * 240))


@pytest.mark.parametrize(
    "field,value",
    [
        ("question_id", False),
        ("option_id", "bad option"),
        ("support", "not an array"),
        ("support", [{"evidence_id": OFFERED, "quote": "x"}] * 3),
        ("support", [{"evidence_id": OFFERED, "quote": "x" * 1201}]),
        ("support", [{"evidence_id": "unknown", "quote": PASSAGE}]),
        ("support", [{"evidence_id": OFFERED, "quote": PASSAGE, "extra": 1}]),
        ("points", 1),
    ],
)
def test_packet_rejects_out_of_bound_or_extraneous_answer_fields(field: str, value: JsonValue) -> None:
    raw = {
        "candidate_id": "candidate",
        "row_input_fingerprint": "c" * 64,
        "answers": [{"question_id": "effect", "option_id": "unknown", "support": [], field: value}],
    }
    with pytest.raises(ValidationError, match=field):
        ScorePacket.model_validate_json(json.dumps(raw))


def test_packet_rejects_more_than_eight_answers() -> None:
    with pytest.raises(ValidationError, match="too_long"):
        packet(*(Fact(f"q{i}", "present") for i in range(9)))


@pytest.mark.parametrize(
    "risks,severities,actions,axis",
    [
        ({"family.1"}, {"low"}, {"ask"}, "risk"),
        ({"family.1", "family.2"}, {"medium"}, {"ask"}, "severity"),
        ({"family.1", "family.2"}, {"low"}, {"allow"}, "action"),
    ],
)
def test_dormant_awards_use_the_effective_taxonomy(
    risks: set[str], severities: set[str], actions: set[str], axis: str
) -> None:
    tree = DormantTree.model_validate(authored(enabled=False))
    with pytest.raises(ValueError, match=axis):
        validate_tree_references(tree, risk_ids=risks, severity_ids=severities, action_ids=actions)


@pytest.mark.parametrize("risk_id", ["other", "foreign.1", None])
def test_dormant_resolved_risk_is_optional_but_never_reserved_or_foreign(risk_id: str | None) -> None:
    ambiguous = {**guard("incomplete", "ambiguous", docs=["partial"]), "resolved_risk_id": risk_id}
    tree = DormantTree.model_validate(authored(enabled=False, guards=[ambiguous]))
    risks = {"family.1", "family.2", "other"}

    if risk_id is None:
        validate_tree_references(tree, risk_ids=risks, severity_ids={"low"}, action_ids={"ask"})
    else:
        with pytest.raises(ValueError, match="risk"):
            validate_tree_references(tree, risk_ids=risks, severity_ids={"low"}, action_ids={"ask"})


def test_private_rubric_edits_change_identity_but_not_the_model_menu(tree: EnabledTree) -> None:
    updated = EnabledTree.model_validate(
        authored(
            rules=[rule("changed", {"effect": ["present"]}, ("risk", "private_risk", 71))],
            guards=[guard("private_guard", "no_evidence", docs=["absent"])],
        )
    )
    expected = {"schema_version": 2, "questions": authored()["questions"]}

    assert scoring_tree_menu(tree) == scoring_tree_menu(updated) == expected
    assert scoring_tree_digest(tree) != scoring_tree_digest(updated)
    assert scoring_tree_digest(tree) == scoring_tree_digest(
        EnabledTree.model_validate_json(tree.model_dump_json())
    )
