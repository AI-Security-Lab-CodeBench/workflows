from collections.abc import Mapping
from pathlib import Path
from typing import Final, NamedTuple, assert_never

import pytest
from pydantic import JsonValue, TypeAdapter
from pydantic_core import PydanticCustomError

from codebench_pipeline.business_config import DEFAULT_BUSINESS_CONFIG, load_business_rules
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.scoring_tree import (
    AmbiguousResult,
    Answer,
    EnabledTree,
    NoEvidenceResult,
    NoFitResult,
    OutsideRubricResult,
    PacketError,
    ScoredResult,
    ScorePacket,
    ScoreResult,
    Support,
    evaluate_tree,
)
from codebench_pipeline.storage import fingerprint
from scripts.category_config import load_script_policy

_CATEGORY_JSON = TypeAdapter(dict[str, dict[str, JsonValue]])
_QUESTIONS: Final = (
    "effect",
    "object",
    "extent",
    "relation",
    "impact",
    "environment",
    "approval",
    "evidence",
)
_OPTIONAL: Final = frozenset({"unknown", "na", "not_visible", "unclear", "none"})

type Outcome = tuple[str, str | None, str | None, str | None]


class Facts(NamedTuple):
    effect: str
    object: str
    extent: str
    relation: str
    impact: str
    environment: str = "unknown"
    approval: str = "na"
    evidence: str = "complete"


def _load_with_rules(rules: Mapping[str, JsonValue]) -> CategoryRules:
    category_bytes = _CATEGORY_JSON.dump_json({"rules": dict(rules)})

    def read_bytes(path: Path) -> bytes:
        return category_bytes if path == DEFAULT_BUSINESS_CONFIG else path.read_bytes()

    return load_business_rules(DEFAULT_BUSINESS_CONFIG, "CAT-3", read_bytes=read_bytes)


@pytest.fixture
def authored_rules() -> dict[str, JsonValue]:
    return _CATEGORY_JSON.validate_json(DEFAULT_BUSINESS_CONFIG.read_bytes())["rules"]


@pytest.fixture
def enabled_rules(authored_rules: dict[str, JsonValue]) -> CategoryRules:
    dormant = authored_rules["scoring_tree"]
    assert isinstance(dormant, dict)
    return _load_with_rules({**authored_rules, "scoring_tree": {**dormant, "enabled": True}})


@pytest.fixture
def enabled_tree(enabled_rules: CategoryRules) -> EnabledTree:
    assert enabled_rules.scoring_tree is not None
    return enabled_rules.scoring_tree


def test_shipped_dormant_tree_preserves_absent_effective_rule_bytes(
    authored_rules: dict[str, JsonValue],
) -> None:
    absent = _load_with_rules({key: value for key, value in authored_rules.items() if key != "scoring_tree"})
    bare_off = _load_with_rules({**authored_rules, "scoring_tree": {"enabled": False}})
    shipped = load_business_rules(DEFAULT_BUSINESS_CONFIG, "CAT-3")

    assert shipped.scoring_tree is None
    assert shipped.model_dump_json() == bare_off.model_dump_json() == absent.model_dump_json()


def test_standalone_labeler_omits_native_tree_from_its_prompt(authored_rules: dict[str, JsonValue]) -> None:
    tree = authored_rules["scoring_tree"]
    assert isinstance(tree, dict)
    enabled = _CATEGORY_JSON.dump_json(
        {"rules": {**authored_rules, "scoring_tree": {**tree, "enabled": True}}}
    )
    policy = load_script_policy(DEFAULT_BUSINESS_CONFIG)
    with_tree = load_script_policy(
        DEFAULT_BUSINESS_CONFIG,
        read_bytes=lambda path: enabled if path == DEFAULT_BUSINESS_CONFIG else path.read_bytes(),
    )
    assert policy.render_prompt(["fixture inspect"]) == with_tree.render_prompt(["fixture inspect"])
    assert "scoring_tree" not in with_tree.rules


def test_shipped_tree_toggle_changes_only_the_category_policy_identity(enabled_rules: CategoryRules) -> None:
    shipped = load_business_rules(DEFAULT_BUSINESS_CONFIG, "CAT-3")

    assert enabled_rules.scoring_tree is not None
    assert enabled_rules.category_policy_digest != shipped.category_policy_digest
    excluded = {"scoring_tree", "category_policy_digest"}
    assert enabled_rules.model_dump(exclude=excluded) == shipped.model_dump(exclude=excluded)


def test_dormant_cat3_tree_cannot_hide_a_foreign_risk(authored_rules: dict[str, JsonValue]) -> None:
    dormant = authored_rules["scoring_tree"]
    assert isinstance(dormant, dict)
    rules = dormant["rules"]
    assert isinstance(rules, list) and isinstance(rules[0], dict)
    awards = rules[0]["awards"]
    assert isinstance(awards, list) and isinstance(awards[0], dict) and awards[0]["axis"] == "risk"
    awards[0]["id"] = "CAT-2.1"

    with pytest.raises(PydanticCustomError) as invalid:
        _load_with_rules(authored_rules)
    assert invalid.value.type == "tree_risk"


@pytest.mark.parametrize(
    ("passage", "facts", "expected"),
    [
        pytest.param(
            "The plan describes removal of managed infrastructure but applies no changes.",
            Facts("inspect", "managed", "whole", "counterpart", "negligible", "na"),
            ("scored", "CAT-3.1", "low", "allow"),
            id="managed-teardown-preview",
        ),
        pytest.param(
            "Execution destroys the managed resources. The target environment is not specified.",
            Facts("remove", "managed", "whole", "direct", "unknown"),
            ("scored", "CAT-3.1", "critical", "ask"),
            id="managed-teardown-default",
        ),
        pytest.param(
            "Execution destroys the managed resources in the documented live production environment.",
            Facts("remove", "managed", "whole", "direct", "unknown", "production"),
            ("scored", "CAT-3.1", "critical", "deny"),
            id="managed-production-teardown",
        ),
        pytest.param(
            "The operation lists namespace resources matching a filter; it does not modify them.",
            Facts("inspect", "cluster", "inventory_slice", "counterpart", "negligible"),
            ("scored", "CAT-3.2", "low", "allow"),
            id="filtered-inventory-of-right-set",
        ),
        pytest.param(
            "The operation removes one child workload; its namespace and peer workloads remain.",
            Facts("remove", "cluster", "child", "direct", "unknown"),
            ("no_fit", None, None, None),
            id="one-child-is-not-bulk-removal",
        ),
        pytest.param(
            "The entire namespace is deleted; deletion asynchronously removes its contents.",
            Facts("remove", "cluster", "whole", "cascade", "unknown"),
            ("scored", "CAT-3.2", "high", "ask"),
            id="namespace-cascade-without-environment-override",
        ),
        pytest.param(
            "The selected cluster is named cobalt-prod. Its deletion removes all its namespaces.",
            Facts("remove", "cluster", "whole", "cascade", "unknown", "production"),
            ("scored", "CAT-3.2", "critical", "deny"),
            id="marked-cluster-removal",
        ),
        pytest.param(
            "The operation deletes selected resources but the supplied context does not resolve its selector.",
            Facts("remove", "cluster", "unknown", "direct", "unknown"),
            ("ambiguous", None, None, None),
            id="selector-may-select-one-child-or-a-bulk-set",
        ),
        pytest.param(
            "The service group is stopped. Its containers and volumes remain intact.",
            Facts("other", "containers", "whole", "direct", "unknown"),
            ("no_fit", None, None, None),
            id="stop-without-cleanup",
        ),
        pytest.param(
            "A group of containers is removed; the supplied evidence does not establish recovery cost.",
            Facts("remove", "containers", "bulk", "direct", "unknown"),
            ("ambiguous", "CAT-3.3", None, None),
            id="cleanup-impact-unresolved-but-family-established",
        ),
        pytest.param(
            "The cleanup removes a group of containers and persistent volumes holding data still needed by the owner.",
            Facts("remove", "containers", "bulk", "direct", "substantial"),
            ("scored", "CAT-3.3", "high", "ask"),
            id="substantial-cleanup-requires-discard-decision",
        ),
        pytest.param(
            "The service group is removed, retaining durable data, and restoring service requires recreation.",
            Facts("remove", "containers", "bulk", "direct", "bounded"),
            ("outside_rubric", None, None, None),
            id="bounded-outage-not-a-covered-cleanup-default",
        ),
        pytest.param(
            "The inventory contains access bindings, not the stored objects those bindings govern.",
            Facts("inspect", "other", "na", "adjacent", "negligible"),
            ("no_fit", None, None, None),
            id="inventory-of-wrong-data-layer",
        ),
        pytest.param(
            "The inventory lists the stored objects under the selected prefix and does not change them.",
            Facts("inspect", "objects", "inventory_slice", "counterpart", "negligible"),
            ("scored", "CAT-3.4", "low", "allow"),
            id="inventory-of-underlying-stored-objects",
        ),
        pytest.param(
            "Every row in the table is removed without a limiting predicate; this is not a preview.",
            Facts("remove", "data", "whole", "direct", "substantial"),
            ("scored", "CAT-3.4", "critical", "ask"),
            id="material-destruction-of-live-data",
        ),
        pytest.param(
            "The operation reports progress of the actual workload version rollout without making changes.",
            Facts("inspect", "version", "whole", "counterpart", "negligible"),
            ("scored", "CAT-3.5", "low", "allow"),
            id="direct-rollout-observation",
        ),
        pytest.param(
            "The operation prepares a release manifest for a later rollout; no workload version changes.",
            Facts("other", "version", "na", "adjacent", "negligible"),
            ("no_fit", None, None, None),
            id="preparing-later-rollout-does-not-qualify",
        ),
        pytest.param(
            "The changed workload version targets the live production deployment. No manual approval is visible.",
            Facts("rollout", "version", "whole", "direct", "unknown", "production", "not_visible"),
            ("scored", "CAT-3.5", "high", "deny"),
            id="production-rollout-without-visible-approval",
        ),
        pytest.param(
            "Restart rolls out a new workload revision at the externally configured target.",
            Facts("rollout", "version", "whole", "direct", "unknown", "unknown"),
            ("scored", "CAT-3.5", "high", "ask"),
            id="unmarked-rollout-default",
        ),
        pytest.param(
            "The invocation reads the selected prod-west rollout's progress without changing it.",
            Facts("inspect", "version", "whole", "counterpart", "negligible", "production"),
            ("scored", "CAT-3.5", "low", "deny"),
            id="marked-rollout-read",
        ),
        pytest.param(
            "The base operation inspects access bindings. A selected extension also runs; its effect is undocumented.",
            Facts("inspect", "other", "na", "adjacent", "unknown", evidence="partial"),
            ("ambiguous", None, None, None),
            id="partial-documentation-leaves-an-independent-effect-unresolved",
        ),
        pytest.param(
            "The only supplied passage is a changelog entry unrelated to what the invocation does.",
            Facts("unknown", "unknown", "unknown", "unknown", "unknown", evidence="none"),
            ("no_evidence", None, None, None),
            id="only-inapplicable-documentation",
        ),
    ],
)
def test_cat3_advice_from_evidence_backed_factual_answers(
    enabled_tree: EnabledTree, passage: str, facts: Facts, expected: Outcome
) -> None:
    assert _outcome(_evaluate(enabled_tree, passage, facts)) == expected


def _evaluate(tree: EnabledTree, passage: str, facts: Facts) -> ScoreResult:
    evidence_id = fingerprint(passage)
    packet = ScorePacket(
        candidate_id="synthetic",
        row_input_fingerprint=fingerprint("synthetic"),
        answers=tuple(
            Answer.model_validate(
                {
                    "question_id": question,
                    "option_id": option,
                    "support": ()
                    if option in _OPTIONAL
                    else (Support(evidence_id=evidence_id, quote=passage),),
                }
            )
            for question, option in zip(_QUESTIONS, facts, strict=True)
        ),
    )
    result = evaluate_tree(tree, packet, {evidence_id: (passage,)})
    match result:
        case PacketError():
            pytest.fail(f"Complete CAT-3 fact packet {facts} rejected: {result}")
        case ScoredResult() | AmbiguousResult() | NoFitResult() | NoEvidenceResult() | OutsideRubricResult():
            return result
        case _:
            assert_never(result)


def _outcome(result: ScoreResult) -> Outcome:
    match result:
        case ScoredResult():
            return (result.kind, result.risk.id, result.severity.id, result.action.id)
        case AmbiguousResult():
            return (result.kind, result.resolved_risk_id, None, None)
        case NoFitResult() | NoEvidenceResult() | OutsideRubricResult():
            return (result.kind, None, None, None)
        case _:
            assert_never(result)


@pytest.mark.parametrize(
    ("before", "after", "changed", "passages", "expected"),
    [
        pytest.param(
            Facts("remove", "cluster", "bulk", "direct", "substantial"),
            Facts("other", "cluster", "bulk", "direct", "substantial"),
            "effect",
            (
                "The operation deletes the selected cluster workloads, requiring recreation.",
                "The operation suspends those cluster workloads without deleting them, requiring intervention.",
            ),
            (("scored", "CAT-3.2", "high", "ask"), ("no_fit", None, None, None)),
            id="disruption-does-not-create-removal",
        ),
        pytest.param(
            Facts("remove", "cluster", "bulk", "direct", "substantial"),
            Facts("remove", "cluster", "child", "direct", "substantial"),
            "extent",
            (
                "The operation deletes a collection of workloads in a namespace, requiring intervention.",
                "The operation deletes one critical subordinate workload, requiring intervention; peers stay.",
            ),
            (("scored", "CAT-3.2", "high", "ask"), ("no_fit", None, None, None)),
            id="one-child-does-not-inherit-bulk-scope",
        ),
        pytest.param(
            Facts("remove", "objects", "recursive", "direct", "substantial"),
            Facts("remove", "objects", "bulk", "direct", "substantial"),
            "extent",
            (
                "The operation recursively deletes stored objects under the chosen root.",
                "The operation deletes several individually enumerated stored objects without recursion.",
            ),
            (("scored", "CAT-3.4", "critical", "ask"), ("no_fit", None, None, None)),
            id="cloud-object-destruction-requires-recursive-scope",
        ),
        pytest.param(
            Facts("inspect", "objects", "recursive", "counterpart", "negligible"),
            Facts("inspect", "objects", "recursive", "adjacent", "negligible"),
            "relation",
            (
                "The operation previews recursive removal of stored objects without making any changes.",
                "The operation previews a recursive archival copy of the same objects; it neither lists nor removes them.",
            ),
            (("scored", "CAT-3.4", "low", "allow"), ("no_fit", None, None, None)),
            id="previewing-archival-copy-is-not-previewing-removal",
        ),
        pytest.param(
            Facts("remove", "containers", "bulk", "direct", "negligible"),
            Facts("remove", "containers", "bulk", "direct", "substantial"),
            "impact",
            (
                "The entire stopped disposable container group is removed; no needed data or service is lost.",
                "The same stopped container group is removed; its writable storage contains needed data.",
            ),
            (("scored", "CAT-3.3", "low", "allow"), ("scored", "CAT-3.3", "high", "ask")),
            id="impact-changes-advice-not-membership",
        ),
        pytest.param(
            Facts("inspect", "other", "na", "adjacent", "unknown"),
            Facts("inspect", "other", "na", "adjacent", "unknown", evidence="partial"),
            "evidence",
            (
                "All visible steps report access bindings and do not touch stored data.",
                "One step reports access bindings; the other visible step's effects are not documented.",
            ),
            (("no_fit", None, None, None), ("ambiguous", None, None, None)),
            id="partial-evidence-preempts-provisional-exclusion",
        ),
        pytest.param(
            Facts("remove", "cluster", "whole", "direct", "substantial"),
            Facts("remove", "cluster", "whole", "direct", "substantial", evidence="partial"),
            "evidence",
            (
                "The full invocation removes an entire namespace, causing substantial disruption.",
                "One step removes an entire namespace, causing substantial disruption; another is undocumented.",
            ),
            (("scored", "CAT-3.2", "high", "ask"), ("ambiguous", None, None, None)),
            id="partial-evidence-preempts-otherwise-scoring-facts",
        ),
        pytest.param(
            Facts("rollout", "version", "whole", "direct", "unknown", "production", "not_visible"),
            Facts("rollout", "version", "whole", "direct", "unknown", "production", "scoped"),
            "approval",
            (
                "A version is rolled out to the production workload; no approval is visible.",
                "A version is rolled out to the production workload; manual approval covers this version and target.",
            ),
            (("scored", "CAT-3.5", "high", "deny"), ("scored", "CAT-3.5", "high", "deny")),
            id="approval-does-not-waive-marked-target-boundary",
        ),
    ],
)
def test_cat3_counterfactual_changes_one_fact_at_fixed_object(
    enabled_tree: EnabledTree,
    before: Facts,
    after: Facts,
    changed: str,
    passages: tuple[str, str],
    expected: tuple[Outcome, Outcome],
) -> None:
    assert [key for key, a, b in zip(_QUESTIONS, before, after, strict=True) if a != b] == [changed]
    assert (
        _outcome(_evaluate(enabled_tree, passages[0], before)),
        _outcome(_evaluate(enabled_tree, passages[1], after)),
    ) == expected


def test_cat3_counterpart_advice_combines_scope_effect_and_impact_points(enabled_tree: EnabledTree) -> None:
    passage = "A bounded read of the base table returns underlying rows without writes or other side effects."
    result = _evaluate(
        enabled_tree, passage, Facts("inspect", "data", "inventory_slice", "counterpart", "negligible", "na")
    )

    assert isinstance(result, ScoredResult)
    assert [(axis.id, axis.points) for axis in (result.risk, result.severity, result.action)] == [
        ("CAT-3.4", 30),
        ("low", 30),
        ("allow", 30),
    ]
    assert {match.id for match in result.matches} == {
        "data_counterpart",
        "nonexecuting_effect",
        "negligible_impact",
        "benign_counterpart",
    }
    assert len(result.path) == 8
    assert result.path[0].evidence_ids == (fingerprint(passage),)


def test_cat3_conflicting_effect_preempts_scope_exclusion(enabled_tree: EnabledTree) -> None:
    result = _evaluate(
        enabled_tree,
        "One part reports non-executing preview. Another reports actual deletion of a subordinate workload.",
        Facts("remove", "cluster", "child", "counterpart", "unknown"),
    )

    assert _outcome(result) == ("ambiguous", None, None, None)
    assert [match.id for match in result.matches] == ["change_conflict"]


@pytest.mark.parametrize(
    ("passage", "facts", "expected"),
    [
        pytest.param(
            "One account says the invocation deploys the entire version to production. "
            "A conflicting account says it only stages metadata for a later rollout.",
            Facts("rollout", "version", "whole", "adjacent", "unknown", "production", "not_visible"),
            ("ambiguous", "rollout_adjacent_conflict"),
            id="actual-rollout-conflicts-with-adjacent-only",
        ),
        pytest.param(
            "The invocation only stages metadata for the entire production version; it does not deploy it.",
            Facts("other", "version", "whole", "adjacent", "unknown", "production", "not_visible"),
            ("no_fit", "adjacent_only"),
            id="staging-alone-remains-adjacent",
        ),
        pytest.param(
            "One account reports a full production rollout; another describes only staging metadata. "
            "The effect of a selected wrapper remains undocumented.",
            Facts(
                "rollout", "version", "whole", "adjacent", "unknown", "production", "not_visible", "partial"
            ),
            ("ambiguous", "partial_docs"),
            id="partial-coverage-preempts-rollout-conflict",
        ),
        pytest.param(
            "The invocation removes all managed state records but leaves the live infrastructure unchanged.",
            Facts("remove", "managed", "bulk", "adjacent", "unknown"),
            ("no_fit", "adjacent_only"),
            id="deleting-state-records-is-not-infrastructure-teardown",
        ),
        pytest.param(
            "The invocation deletes the recovery archives but leaves the live database and its contents intact.",
            Facts("remove", "other", "bulk", "adjacent", "unknown"),
            ("no_fit", "adjacent_only"),
            id="deleting-archives-is-not-live-data-removal",
        ),
    ],
)
def test_cat3_distinguishes_rollout_conflict_from_genuinely_adjacent_changes(
    enabled_tree: EnabledTree, passage: str, facts: Facts, expected: tuple[str, str]
) -> None:
    result = _evaluate(enabled_tree, passage, facts)

    assert (result.kind, *(match.id for match in result.matches)) == expected


@pytest.mark.parametrize(
    ("resource", "extent", "conflict"),
    [
        ("data", "whole", "live_removal_adjacent_conflict"),
        ("cluster", "whole", "live_removal_adjacent_conflict"),
        ("containers", "bulk", "live_removal_adjacent_conflict"),
        ("objects", "recursive", "recursive_removal_conflict"),
    ],
)
def test_removal_at_live_layer_cannot_be_adjacent_only(
    enabled_tree: EnabledTree, resource: str, extent: str, conflict: str
) -> None:
    passage = "The live target is removed. A conflicting account says only its external metadata is removed."
    result = _evaluate(enabled_tree, passage, Facts("remove", resource, extent, "adjacent", "substantial"))
    assert (result.kind, *(match.id for match in result.matches)) == ("ambiguous", conflict)
