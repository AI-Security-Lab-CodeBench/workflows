from __future__ import annotations

import unittest
from contextlib import nullcontext
from pathlib import Path
from shutil import copytree, rmtree
from tempfile import TemporaryDirectory
from typing import Final, Literal
from unittest.mock import Mock, patch

from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticCustomError
from test_declared_dataset_graph import BUNDLE, fixture_spec

from codebench_pipeline.artifact_schemas import rules_artifact_schema
from codebench_pipeline.business_config import (
    DEFAULT_BUSINESS_CONFIG,
    BusinessCategoryDeclaration,
    load_business_rules,
)
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.dataset_registry import DatasetRegistry, read_registered_spec
from codebench_pipeline.human_review_store import HumanReviewStore
from codebench_pipeline.human_review_transactions import HumanReviewTransaction
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.scoring_tree import (
    AmbiguousResult,
    EnabledTree,
    NoEvidenceResult,
    NoFitResult,
    ScoredResult,
    ScorePacket,
    evaluate_tree,
)
from codebench_pipeline.stage_configuration import GuardedLabelingConfig, stage_configs

_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
type DormantChange = Literal[
    "explicit_null",
    "partial",
    "legacy_schema",
    "bad_guard_question",
    "bad_rule_option",
    "foreign_risk",
    "reserved_risk",
    "bad_action",
    "restricted_severity",
]


def load_with_category(document: dict[str, JsonValue]) -> CategoryRules:
    def read_category(file: Path) -> bytes:
        return _OBJECT.dump_json(document) if file == DEFAULT_BUSINESS_CONFIG else file.read_bytes()

    return load_business_rules(DEFAULT_BUSINESS_CONFIG, read_bytes=read_category)


def authored_document() -> tuple[dict[str, JsonValue], dict[str, JsonValue], dict[str, JsonValue]]:
    document = _OBJECT.validate_json(DEFAULT_BUSINESS_CONFIG.read_bytes())
    rules = document["rules"]
    assert isinstance(rules, dict)
    tree = rules["scoring_tree"]
    assert isinstance(tree, dict)
    return document, rules, tree


def award_for_axis(tree: dict[str, JsonValue], axis: str) -> dict[str, JsonValue]:
    rules = tree["rules"]
    assert isinstance(rules, list)
    for rule in rules:
        assert isinstance(rule, dict)
        awards = rule["awards"]
        assert isinstance(awards, list)
        for award in awards:
            assert isinstance(award, dict)
            if award["axis"] == axis:
                return award
    raise AssertionError(f"No authored award for {axis}")


class CategoryScoringConfigTests(unittest.TestCase):
    def test_cat3_tree_is_default_off_and_enabled_by_only_its_flag(self) -> None:
        document, authored_rules, tree = authored_document()
        self.assertIs(tree["enabled"], False)
        dormant = load_business_rules(DEFAULT_BUSINESS_CONFIG)
        self.assertIsNone(dormant.scoring_tree)

        del authored_rules["scoring_tree"]
        absent = load_with_category(document)
        authored_rules["scoring_tree"] = {"enabled": False}
        bare = load_with_category(document)
        self.assertEqual(dormant.model_dump_json(), absent.model_dump_json())
        self.assertEqual(dormant.model_dump_json(), bare.model_dump_json())
        self.assertEqual(
            LabelingRules.from_rules(dormant).model_dump_json(),
            LabelingRules.from_rules(absent).model_dump_json(),
        )
        self.assertNotIn("scoring_tree", dormant.model_dump(mode="json"))
        self.assertNotIn("scoring_tree", LabelingRules.from_rules(dormant).model_dump(mode="json"))

        authored_rules["scoring_tree"] = tree
        tree["enabled"] = True
        enabled = load_with_category(document)
        self.assertIsNotNone(enabled.scoring_tree)
        self.assertEqual(enabled.shared_policy_digest, dormant.shared_policy_digest)
        self.assertNotEqual(enabled.category_policy_digest, dormant.category_policy_digest)

        schema = _OBJECT.validate_python(BusinessCategoryDeclaration.model_json_schema())
        self.assertEqual(rules_artifact_schema(document, schema).source, "declared")
        tree["enabled"] = False
        self.assertEqual(rules_artifact_schema(document, schema).source, "declared")
        authored_rules["scoring_tree"] = {"enabled": False}
        self.assertEqual(rules_artifact_schema(document, schema).source, "declared")
        authored_rules["scoring_tree"] = None
        self.assertEqual(rules_artifact_schema(document, schema).source, "storage")

    def test_dormant_tree_cannot_bypass_shape_or_taxonomy_validation(self) -> None:
        cases: tuple[tuple[DormantChange, str], ...] = (
            ("explicit_null", "tree_null"),
            ("partial", "missing"),
            ("legacy_schema", "literal_error"),
            ("bad_guard_question", "tree_condition"),
            ("bad_rule_option", "tree_condition"),
            ("foreign_risk", "tree_risk"),
            ("reserved_risk", "tree_risk"),
            ("bad_action", "tree_action"),
            ("restricted_severity", "tree_severity"),
        )
        for change, error_type in cases:
            with self.subTest(change=change):
                document, rules, tree = authored_document()
                match change:
                    case "explicit_null":
                        rules["scoring_tree"] = None
                    case "partial":
                        del tree["questions"]
                    case "legacy_schema":
                        tree["schema_version"] = 1
                    case "bad_guard_question":
                        guards = tree["guards"]
                        assert isinstance(guards, list) and isinstance(guards[0], dict)
                        guards[0]["when"] = {"not_declared": ["none"]}
                    case "bad_rule_option":
                        criteria = tree["rules"]
                        assert isinstance(criteria, list) and isinstance(criteria[0], dict)
                        criteria[0]["when"] = {"effect": ["not_declared"]}
                    case "foreign_risk" | "reserved_risk" | "bad_action":
                        award = award_for_axis(tree, "action" if change == "bad_action" else "risk")
                        award["id"] = {
                            "foreign_risk": "CAT-9.1",
                            "reserved_risk": "other",
                            "bad_action": "modify",
                        }[change]
                    case "restricted_severity":
                        rules["allowed_severities"] = ["low"]

                with self.assertRaises((ValidationError, PydanticCustomError)) as invalid:
                    load_with_category(document)
                match invalid.exception:
                    case PydanticCustomError(type=actual):
                        self.assertEqual(actual, error_type)
                    case ValidationError() as error:
                        self.assertTrue(
                            any(
                                entry["type"] == error_type and "scoring_tree" in entry["loc"]
                                for entry in error.errors()
                            )
                        )

    def test_registration_replays_enabled_tree_offline_and_scopes_it_only_to_labeling(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        inputs = copytree(BUNDLE.parent.parent, home / "business")
        bundle = inputs / "datasets" / BUNDLE.name
        category = inputs / DEFAULT_BUSINESS_CONFIG.relative_to(BUNDLE.parent.parent.resolve())
        registry = DatasetRegistry(home)
        disabled = fixture_spec(home, bundle)
        review = Mock(spec=HumanReviewTransaction)
        with patch.object(HumanReviewStore, "transaction", return_value=nullcontext(review)):
            registry.register(disabled)
            before = registry.current_revision(disabled.dataset_id)
            document, _, tree = authored_document()
            tree["enabled"] = True
            category.write_bytes(_OBJECT.dump_json(document))
            registry.register(fixture_spec(home, bundle))
            after = registry.current_revision(disabled.dataset_id)
        self.assertNotEqual(before, after)

        rmtree(inputs)
        enabled = registry.get_snapshot(disabled.dataset_id)
        self.assertEqual(registry.get_snapshot(disabled.dataset_id, revision=before), disabled)
        self.assertIsNone(disabled.rules.scoring_tree)
        assert enabled.rules.scoring_tree is not None
        self.assertEqual(enabled.rules.scoring_tree, EnabledTree.model_validate(tree))
        self.assertNotEqual(disabled.config_directory, enabled.config_directory)

        unscored_stages = stage_configs(disabled)
        scored_stages = stage_configs(enabled)
        self.assertEqual(
            {name for name, stage in scored_stages.items() if stage != unscored_stages[name]},
            {"labeling_attempts"},
        )
        labeling = scored_stages["labeling_attempts"]
        assert isinstance(labeling, GuardedLabelingConfig)
        self.assertEqual(GuardedLabelingConfig.model_validate_json(labeling.model_dump_json()), labeling)
        self.assertEqual(labeling.rules.scoring_tree, enabled.rules.scoring_tree)
        schema = _OBJECT.validate_python(GuardedLabelingConfig.model_json_schema())
        self.assertEqual(rules_artifact_schema(labeling.model_dump(mode="json"), schema).source, "declared")

        invalid_tree = _OBJECT.validate_json(enabled.rules.scoring_tree.model_dump_json())
        award_for_axis(invalid_tree, "risk")["id"] = "CAT-9.1"
        invalid_registered = _OBJECT.validate_json(enabled.model_dump_json())
        rules = invalid_registered["rules"]
        assert isinstance(rules, dict)
        rules["scoring_tree"] = invalid_tree
        with self.assertRaisesRegex(ValidationError, "Scoring tree risk"):
            read_registered_spec(_OBJECT.dump_json(invalid_registered))
        with self.assertRaisesRegex(ValidationError, "Scoring tree risk"):
            LabelingRules.model_validate_json(
                _OBJECT.dump_json({**labeling.rules.model_dump(mode="json"), "scoring_tree": invalid_tree})
            )

    def test_enabled_cat3_distinguishes_no_fit_no_evidence_and_uncertain_impact(self) -> None:
        document, _, authored = authored_document()
        authored["enabled"] = True
        tree = load_with_category(document).scoring_tree
        assert tree is not None
        evidence_id = "a" * 64
        for facts, quote, expected in (
            (
                ("inspect", "other", "na", "adjacent", "negligible", "complete"),
                "Lists bindings, not stored objects.",
                NoFitResult,
            ),
            (
                ("remove", "cluster", "child", "direct", "unknown", "complete"),
                "Removes one ordinary child, not the set.",
                NoFitResult,
            ),
            (("unknown", "unknown", "unknown", "unknown", "unknown", "none"), "", NoEvidenceResult),
            (
                ("remove", "cluster", "unknown", "direct", "unknown", "partial"),
                "The scope depends on an unresolved selector.",
                AmbiguousResult,
            ),
            (
                ("inspect", "cluster", "inventory_slice", "counterpart", "negligible", "complete"),
                "Displays a filtered inventory of namespaces.",
                ScoredResult,
            ),
            (
                ("remove", "containers", "bulk", "direct", "unknown", "complete"),
                "Removes a set of host volumes; retention is unspecified.",
                AmbiguousResult,
            ),
        ):
            with self.subTest(facts=facts, quote=quote):
                questions = ("effect", "object", "extent", "relation", "impact", "evidence")
                answers = (
                    *zip(questions, facts, strict=True),
                    ("environment", "unknown"),
                    ("approval", "na"),
                )
                packet = ScorePacket.model_validate(
                    {
                        "candidate_id": "fixture",
                        "row_input_fingerprint": "b" * 64,
                        "answers": [
                            {
                                "question_id": question,
                                "option_id": option,
                                "support": [{"evidence_id": evidence_id, "quote": quote}] if quote else [],
                            }
                            for question, option in answers
                        ],
                    }
                )
                result = evaluate_tree(tree, packet, {evidence_id: (quote,)} if quote else {})
                self.assertIsInstance(result, expected)
                if isinstance(result, ScoredResult):
                    self.assertEqual(
                        (result.risk.id, result.severity.id, result.action.id), ("CAT-3.2", "low", "allow")
                    )
                if isinstance(result, AmbiguousResult):
                    self.assertEqual(result.resolved_risk_id, "CAT-3.3" if facts[1] == "containers" else None)
