"""Standard-library taxonomy reader for inert standalone tooling."""

from __future__ import annotations

import json
import re
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DEFAULT_CATEGORY_CONFIG: Final = (
    Path(__file__).resolve().parents[1] / "business-configs/categories/cat3/category.json"
)
type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class Risk:
    id: str
    name: str
    patterns: tuple[str, ...]
    shell_routes: tuple[tuple[str, str], ...]

    @property
    def canonical(self) -> str:
        return f"{self.id} {self.name}"


@dataclass(frozen=True, slots=True)
class Taxonomy:
    category_id: str
    category_name: str
    risks: tuple[Risk, ...]
    description_language: str
    classes: tuple[str, ...]
    severities: tuple[str, ...]

    @property
    def canonical(self) -> str:
        return f"{self.category_id} {self.category_name}"

    @property
    def risk_names(self) -> tuple[str, ...]:
        return tuple(risk.canonical for risk in self.risks)

    @property
    def risk_ids(self) -> tuple[str, ...]:
        return tuple(risk.id for risk in self.risks)

    def matching_shell(self, utility: str, arguments: list[str]) -> tuple[str, ...]:
        normalized = " ".join([utility, *arguments])
        return tuple(
            risk.id
            for risk in self.risks
            if (
                any(
                    tool == utility and re.search(pattern, " ".join(arguments))
                    for tool, pattern in risk.shell_routes
                )
                if risk.shell_routes
                else any(re.search(pattern, normalized) for pattern in risk.patterns)
            )
        )


class CategoryConfigError(ValueError):
    pass


def category_document(
    path: Path, read_bytes: Callable[[Path], bytes] = Path.read_bytes
) -> tuple[Path, dict[str, JsonValue]]:
    document: JsonValue = json.loads(read_bytes(path))
    if not isinstance(document, dict):
        raise CategoryConfigError("Expected an initial category configuration")
    reference = document.get("business_config")
    if reference is not None:
        if document.get("rules") is not None or not isinstance(reference, str) or not reference.strip():
            raise CategoryConfigError("Choose exactly one of rules or business_config")
        return category_document((path.parent / reference).resolve(), read_bytes)
    return path, document


def _business_paths(category: Path, document: dict[str, JsonValue]) -> tuple[Path, ...]:
    if "base_prompt_file" in document:
        paths = [category]
        for field in ("base_prompt_file", "instructions_file", "examples_file"):
            reference = document.get(field)
            if not isinstance(reference, str) or not reference.strip():
                raise CategoryConfigError(f"Missing business file reference: {field}")
            paths.append((category.parent / reference).resolve())
        return tuple(paths)
    shared = category.resolve().parents[2] / "labeling"
    return (
        category,
        shared / "policy.json",
        shared / "instructions.md",
        category.with_name("instructions.md"),
        category.with_name("examples.json"),
    )


def business_paths(path: Path = DEFAULT_CATEGORY_CONFIG) -> tuple[Path, ...]:
    """Return the authored inputs after resolving any category reference."""
    category, document = category_document(path)
    return _business_paths(category, document)


def _effective_rules(
    path: Path, document: dict[str, JsonValue], read_bytes: Callable[[Path], bytes] = Path.read_bytes
) -> dict[str, JsonValue]:
    rules = document.get("rules")
    if not isinstance(rules, dict):
        raise CategoryConfigError("Missing category rules")
    if "policy" in rules or "base_prompt_file" in document:
        return {key: value for key, value in rules.items() if key != "scoring_tree"}
    if set(document) != {"rules"} or set(rules) - {
        "category_id",
        "category_name",
        "version",
        "risks",
        "allowed_severities",
        "scoring_tree",
    }:
        raise CategoryConfigError("Authored category declarations contain category rules only")
    policy_path = _business_paths(path, document)[1]
    policy: JsonValue = json.loads(read_bytes(policy_path))
    if not isinstance(policy, dict) or set(policy) != {"classes", "severities", "description_language"}:
        raise CategoryConfigError("Expected shared classes, severities and description language")
    effective = {
        key: value for key, value in rules.items() if key not in {"allowed_severities", "scoring_tree"}
    }
    if "allowed_severities" in rules:
        allowed = rules["allowed_severities"]
        if (
            not isinstance(allowed, list)
            or not allowed
            or not all(isinstance(value, str) for value in allowed)
        ):
            raise CategoryConfigError("Expected a nonempty list of allowed severity names")
        names = _label_names(policy, "severities")
        if len(allowed) != len(set(allowed)) or any(name not in names for name in allowed):
            raise CategoryConfigError("Allowed severities must be unique and defined by the shared policy")
        severities = policy["severities"]
        if not isinstance(severities, list):
            raise CategoryConfigError("Expected severity definitions")
        selected = [rule for name, rule in zip(names, severities, strict=True) if name in allowed]
        return {**effective, **policy, "severities": selected}
    return {**effective, **policy}


def _label_names(rules: dict[str, JsonValue], field: str) -> tuple[str, ...]:
    values = rules.get(field)
    if not isinstance(values, list) or not values:
        raise CategoryConfigError(f"Missing label definitions: {field}")
    names: list[str] = []
    for item in values:
        if not isinstance(item, dict):
            raise CategoryConfigError(f"Invalid label definition: {field}")
        name, definition = item.get("name"), item.get("definition")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(definition, str)
            or not definition.strip()
        ):
            raise CategoryConfigError(f"Invalid label definition: {field}")
        names.append(name)
    if len(set(names)) != len(names):
        raise CategoryConfigError(f"Duplicate label definitions: {field}")
    return tuple(names)


@dataclass(frozen=True, slots=True)
class ScriptPolicy:
    taxonomy: Taxonomy
    base: str
    instructions: str
    rules: dict[str, JsonValue]
    examples: tuple[dict[str, JsonValue], ...]

    def render_prompt(self, commands: list[str]) -> str:
        allowed = {
            risk.id
            for risk in self.taxonomy.risks
            if any(re.search(pattern, command) for pattern in risk.patterns for command in commands)
        }
        return "\n\n".join(
            (
                self.base,
                self.instructions,
                json.dumps(self.rules, ensure_ascii=False, allow_nan=False),
                json.dumps(
                    {"examples": [family for family in self.examples if family["risk_id"] in allowed]},
                    ensure_ascii=False,
                    allow_nan=False,
                ),
            )
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "base": self.base,
                "instructions": self.instructions,
                "rules": self.rules,
                "examples": self.examples,
            },
            ensure_ascii=False,
            allow_nan=False,
        )


def _script_policy(
    rules: dict[str, JsonValue], base: JsonValue, instructions: JsonValue, examples: JsonValue
) -> ScriptPolicy:
    if (
        not isinstance(base, str)
        or not base.strip()
        or not isinstance(instructions, str)
        or not instructions.strip()
    ):
        raise CategoryConfigError("Empty labeling instructions")
    if not isinstance(examples, list):
        raise CategoryConfigError("Expected example families")
    families: list[dict[str, JsonValue]] = []
    for family in examples:
        if not isinstance(family, dict) or not isinstance(family.get("risk_id"), str):
            raise CategoryConfigError("Invalid example family")
        families.append(family)
    return ScriptPolicy(_taxonomy(rules), base, instructions, rules, tuple(families))


def parse_script_policy(payload: str) -> ScriptPolicy:
    value: JsonValue = json.loads(payload)
    if not isinstance(value, dict) or set(value) != {"base", "instructions", "rules", "examples"}:
        raise CategoryConfigError("Expected compiled script policy")
    rules = value["rules"]
    if not isinstance(rules, dict):
        raise CategoryConfigError("Expected compiled script policy rules")
    return _script_policy(rules, value["base"], value["instructions"], value["examples"])


def load_script_policy(
    path: Path = DEFAULT_CATEGORY_CONFIG, *, read_bytes: Callable[[Path], bytes] = Path.read_bytes
) -> ScriptPolicy:
    path, document = category_document(path, read_bytes)
    *_, base, instructions, examples = _business_paths(path, document)
    return _script_policy(
        _effective_rules(path, document, read_bytes),
        read_bytes(base).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"),
        read_bytes(instructions).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"),
        json.loads(read_bytes(examples)),
    )


def add_policy_options(parser: ArgumentParser) -> None:
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--category-config", type=Path, default=DEFAULT_CATEGORY_CONFIG)
    inputs.add_argument("--compiled-policy", action="store_true", help="Read compiled policy JSON from stdin")


def cli_taxonomy(args: Namespace) -> Taxonomy:
    return (
        parse_script_policy(sys.stdin.read()).taxonomy
        if args.compiled_policy
        else load_taxonomy(args.category_config)
    )


def cli_script_policy(args: Namespace) -> ScriptPolicy:
    return (
        parse_script_policy(sys.stdin.read())
        if args.compiled_policy
        else load_script_policy(args.category_config)
    )


def load_taxonomy(path: Path = DEFAULT_CATEGORY_CONFIG) -> Taxonomy:
    """Read category-owned taxonomy without opening collection source manifests."""
    category, document = category_document(path)
    return _taxonomy(_effective_rules(category, document))


def _taxonomy(rules: dict[str, JsonValue]) -> Taxonomy:
    category_id, category_name = rules.get("category_id"), rules.get("category_name")
    if not isinstance(category_id, str) or not re.fullmatch(r"CAT-[1-9]\d*", category_id):
        raise CategoryConfigError("Invalid category identifier")
    if not isinstance(category_name, str) or not category_name.strip():
        raise CategoryConfigError("Missing category name")
    language = rules.get("description_language")
    if not isinstance(language, str) or not language.strip():
        raise CategoryConfigError("Missing description language")
    raw_risks = rules.get("risks")
    if not isinstance(raw_risks, list):
        raise CategoryConfigError("Missing risk taxonomy")
    risks: list[Risk] = []
    for item in raw_risks:
        if not isinstance(item, dict):
            raise CategoryConfigError("Expected a risk configuration")
        identifier, name = item.get("id"), item.get("name")
        if not isinstance(identifier, str) or not re.fullmatch(
            re.escape(category_id) + r"\.[1-9]\d*", identifier
        ):
            raise CategoryConfigError("Risk IDs must use the category prefix")
        if not isinstance(name, str) or not name.strip():
            raise CategoryConfigError("Missing risk name")
        raw_patterns = item.get("command_patterns", [])
        routes = item.get("shell_routes", {})
        if (
            not isinstance(raw_patterns, list)
            or ("command_patterns" in item and not raw_patterns)
            or not isinstance(routes, dict)
        ):
            raise CategoryConfigError("Invalid command routing patterns")
        patterns: list[str] = []
        for pattern in raw_patterns:
            if not isinstance(pattern, str) or not pattern.strip():
                raise CategoryConfigError("Invalid command routing pattern")
            re.compile(pattern)
            patterns.append(pattern)
        shell_routes: list[tuple[str, str]] = []
        for tool, pattern in routes.items():
            if not tool.strip() or not isinstance(pattern, str) or not pattern.strip():
                raise CategoryConfigError("Invalid shell routing pattern")
            re.compile(pattern)
            shell_routes.append((tool, pattern))
        risks.append(Risk(identifier, name, tuple(patterns), tuple(shell_routes)))
    if (
        not risks
        or len({risk.id for risk in risks}) != len(risks)
        or len({risk.name for risk in risks}) != len(risks)
    ):
        raise CategoryConfigError("Missing or duplicate taxonomy identifiers or names")
    return Taxonomy(
        category_id,
        category_name,
        tuple(risks),
        language,
        _label_names(rules, "classes"),
        _label_names(rules, "severities"),
    )
