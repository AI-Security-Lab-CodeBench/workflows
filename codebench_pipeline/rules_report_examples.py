from collections import Counter

from pydantic import Field

from codebench_pipeline.rules_contracts import EvaluationReceipt, Labels, LearnedBundle, Other
from codebench_pipeline.typed_config import ConfigArtifact


class RowExample(ConfigArtifact):
    row: str
    expected: str
    predicted: str
    differing: tuple[str, ...]
    rules: tuple[str, ...]


class RuleExample(ConfigArtifact):
    rule: str
    scope: str
    decision: str
    matched: int
    wrong: int
    false_denies: int


class ReportEvidence(ConfigArtifact):
    bundle: str
    runtime: str
    rows: int
    matched: int
    correct: int
    field_correct: dict[str, int]
    abstained: int
    errors: int
    false_denies: int
    examples: tuple[RowExample, ...]
    rules: tuple[RuleExample, ...]
    rule_support: dict[str, int] = Field(default_factory=dict, exclude_if=lambda value: not value)


def report_evidence(receipt: EvaluationReceipt, bundle: LearnedBundle) -> ReportEvidence:
    axes = ("category", "risk", "severity", "action")
    field_correct: dict[str, int] = {axis: 0 for axis in axes}
    hits: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    denies: Counter[str] = Counter()
    examples: dict[str, RowExample] = {}
    matched = correct = false_denies = errors = 0
    for row in receipt.rows:
        if row.error is not None:
            errors += 1
            continue
        if not isinstance(row.actual, Labels) or isinstance(row.expected, Other):
            continue
        matched += 1
        correct += row.passed
        false_deny = row.actual.action == "deny" and row.expected.action != "deny"
        false_denies += false_deny
        differences = tuple(a for a in axes if getattr(row.expected, a) != getattr(row.actual, a))
        for axis in axes:
            field_correct[axis] += axis not in differences
        hits.update(row.rule_ids)
        if not row.passed:
            wrong.update(row.rule_ids)
        if false_deny:
            denies.update(row.rule_ids)
        kind = "false deny" if false_deny else ", ".join(differences) or "exact"
        if kind not in examples:
            examples[kind] = RowExample(
                row=row.id,
                expected=" / ".join(str(getattr(row.expected, a)) for a in axes),
                predicted=" / ".join(str(getattr(row.actual, a)) for a in axes),
                differing=differences,
                rules=row.rule_ids,
            )
    ordered = sorted(bundle.rules, key=lambda rule: (-wrong[rule.id], -hits[rule.id], rule.id))
    return ReportEvidence(
        bundle=receipt.bundle_sha256,
        runtime=receipt.runtime_version,
        rows=len(receipt.rows),
        matched=matched,
        correct=correct,
        field_correct=field_correct,
        abstained=len(receipt.rows) - matched - errors,
        errors=errors,
        false_denies=false_denies,
        rule_support={rule.id: hits[rule.id] for rule in bundle.rules},
        examples=tuple(
            examples[k] for k in sorted(examples, key=lambda k: (k != "false deny", k != "exact", k))[:8]
        ),
        rules=tuple(
            RuleExample(
                rule=r.id,
                scope=r.scope or "simple",
                decision=r.labels.action,
                matched=hits[r.id],
                wrong=wrong[r.id],
                false_denies=denies[r.id],
            )
            for r in ordered[:8]
        ),
    )
