from dataclasses import dataclass
from hashlib import sha256
from typing import Final, Literal

from codebench_pipeline.models import Digest
from codebench_pipeline.rules_agents import RuleAgent
from codebench_pipeline.rules_capture_facts import AnalysisRow
from codebench_pipeline.rules_construction import (
    Construction,
    direct_pipeline_contrasts,
    requires_direct_pipeline,
)
from codebench_pipeline.rules_contracts import (
    MAX_BUNDLE_BYTES,
    MAX_BUNDLE_RULES,
    Category,
    Diagnostic,
    EvaluationError,
    EvaluationInput,
    EvaluationReceipt,
    Fixture,
    Other,
    Package,
)
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import (
    BashguardClient,
    evaluate_corpus,
    evaluate_package,
    freeze_learned_bundle,
    require_filename_invariance,
)
from codebench_pipeline.rules_grader import Review, grade_rule
from codebench_pipeline.rules_patterns import Requirement, analyze_test, verify_requirement
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact

FINALIZATION_POLICY_VERSION: Final = 5
_OTHER = Other()

class RuleCheck(ConfigArtifact):
    rule_id: str
    hit_ids: tuple[str, ...] = ()
    wrong_ids: tuple[str, ...] = ()
    error_ids: tuple[str, ...] = ()
    diagnostic: Diagnostic | None = None
    receipt: EvaluationReceipt | None = None
    review: Review | None = None


class RequirementCheck(ConfigArtifact):
    requirement_id: str
    status: Literal["unverified", "unimplemented", "rejected", "accepted"]
    checks: tuple[RuleCheck, ...] = ()
    missing_ids: tuple[str, ...] = ()


class FinalizationEvidence(ConfigArtifact):
    input_errors: dict[str, Diagnostic]
    rejected_inputs: tuple[str, ...]
    requirements: tuple[RequirementCheck, ...]
    combined: EvaluationReceipt
    missing_rule_ids: tuple[str, ...]
    deferred_rule_ids: tuple[str, ...] = ()


class ConstructionDedup(ConfigArtifact):
    construction_digests: dict[Category, Digest]
    signatures: dict[str, Digest]


def construction_digests(constructions: tuple[Construction, ...]) -> dict[Category, Digest]:
    return {build.capture.category: sha256(build.model_dump_json().encode()).hexdigest() for build in constructions}


def _effective_package(package: Package, requirement: Requirement) -> Package:
    if requirement.query.simple and requirement.decision.action != "allow":
        # Allow drafts already require native simple scope.
        return package.model_copy(update={"rule": package.rule.model_copy(update={"scope": "simple"})})
    return package


def _package_signature(package: Package) -> Digest:
    return sha256(package.model_dump_json(exclude={"rule": {"id"}}).encode()).hexdigest()


def deduplicate_constructions(constructions: tuple[Construction, ...]) -> ConstructionDedup:
    signatures: dict[str, Digest] = {}
    for build in constructions:
        requirements = {req.id: req for req in build.capture.requirements}
        for decision in build.decisions:
            for candidate in decision.candidates:
                package = _effective_package(candidate.package, requirements[decision.requirement_id])
                # Retain fixture, source and rationale differences. Only the generated ID varies.
                signature = _package_signature(package)
                if package.rule.id in signatures:
                    raise IntegrityError(f"Duplicate constructed rule ID: {package.rule.id}")
                signatures[package.rule.id] = signature
    return ConstructionDedup(construction_digests=construction_digests(constructions), signatures=signatures)


@dataclass(frozen=True, slots=True)
class Finalization:
    packages: tuple[Package, ...]
    evidence: FinalizationEvidence

    @property
    def can_freeze(self) -> bool:
        return (
            not self.evidence.missing_rule_ids
            and not self.evidence.input_errors
            and not self.evidence.combined.replay_errors(self.evidence.rejected_inputs)
            and not any(row.rule_ids and not row.passed for row in self.evidence.combined.rows)
            and not any(check.error_ids for req in self.evidence.requirements for check in req.checks)
            and not any(check.review is None or check.review.grade is None or check.review.run.status != "finished"
                        for req in self.evidence.requirements for check in req.checks)
        )


def _check_rule(
    package: Package, requirement: Requirement, test: Corpus, client: BashguardClient,
    analyses: dict[str, AnalysisRow], controls: tuple[Fixture, ...], review: Review,
) -> RuleCheck:
    rule = package.rule
    support = frozenset(requirement.receipt.positive_ids)
    receipt: EvaluationReceipt | None = None
    hit_ids: tuple[str, ...] = ()
    wrong_ids: tuple[str, ...] = ()
    error_ids: tuple[str, ...] = ()
    try:
        if review.grade is None or review.run.status != "finished" or review.grade.verdict != "accept":
            raise EvaluationError(Diagnostic(code="quality_rejected", message="No affirmative independent review"))
        examples = tuple(EvaluationInput(id=f"variant:{i}", command=command)
                         for i, command in enumerate(review.grade.variants))
        if any(row.analysis is None or requirement.query.matches(row.analysis) is not True
               for row in client.analyze(examples)):
            raise EvaluationError(Diagnostic(code="variant_scope", message="Grader positive outside verified operation"))
        if (
            rule.labels.action == "allow" or rule.labels != requirement.decision or not rule.capture_guarded
            or not set(rule.sources).issubset(test.sources_for(requirement.decision.category))
            or any(test.expected not in (rule.labels, _OTHER) for test in package.tests)
            or not any(test.expected == rule.labels for test in package.tests)
            or not any(test.expected == _OTHER for test in package.tests)
        ):
            raise EvaluationError(Diagnostic(code="requirement_contract", message="Package differs from its requirement"))
        if requires_direct_pipeline(requirement):
            authored = package.tests[:-len(review.grade.fixtures(rule.labels))]
            positives = tuple(test.command for test in authored if test.expected == rule.labels)
            negative = {test.command for test in package.tests if test.expected == _OTHER}
            if not set(direct_pipeline_contrasts(positives)).issubset(negative):
                raise EvaluationError(Diagnostic(
                    code="requirement_contract", message="Direct pipeline package lacks statement-boundary fixtures",
                ))
        replay_package = package
        if controls and rule.labels.action == "deny":
            replay_package = package.model_copy(update={"tests": package.tests + controls})
        receipt = evaluate_package(client, replay_package, test)
        hit_ids = tuple(row.id for row in receipt.rows if rule.id in row.rule_ids)
        wrong_ids = tuple(row.id for row in receipt.rows if row.rule_ids and (not row.passed or row.id not in support))
        error_ids = receipt.replay_errors(requirement.receipt.rejected_inputs) + tuple(
            row.id for row in receipt.fixtures if row.unresolved
        )
        if any(not row.passed for row in receipt.fixtures[len(package.tests):]):
            raise EvaluationError(Diagnostic(code="non_deny_control", message="Deny rule failed a registered control"))
        if not receipt.fixtures_passed:
            raise EvaluationError(Diagnostic(code="fixture_mismatch", message="A native classification fixture failed"))
        if wrong_ids or error_ids or not hit_ids:
            raise EvaluationError(Diagnostic(
                code="test_regression", message="Candidate must hit reviewed support only, without evaluator errors",
            ))
        require_filename_invariance(client, package, receipt, analyses)
    except EvaluationError as error:
        if error.diagnostic.code not in {
            "requirement_contract", "fixture_mismatch", "test_regression", "filename_overfit", "non_deny_control",
            "quality_rejected", "variant_scope",
        }:
            raise
        return RuleCheck(
            rule_id=rule.id, receipt=receipt, hit_ids=hit_ids, wrong_ids=wrong_ids,
            error_ids=error_ids, diagnostic=error.diagnostic, review=review,
        )
    return RuleCheck(rule_id=rule.id, receipt=receipt, hit_ids=hit_ids, review=review)


def _fit_bundle(
    eligible: dict[str, Package], hits: dict[str, set[str]], groups: list[frozenset[str]],
) -> dict[str, Package]:
    """Keep passing siblings together. Only rank requirements when the native bundle would overflow."""
    sizes = {key: len(p.rule.model_dump_json().encode()) + 1 for key, p in eligible.items()}
    remaining = MAX_BUNDLE_BYTES - len(b'{"version":1,"rules":[]}') + 1
    if len(eligible) <= MAX_BUNDLE_RULES and sum(sizes.values()) <= remaining:
        return eligible

    kept: set[str] = set()
    covered: set[str] = set()
    while len(kept) < MAX_BUNDLE_RULES:
        best: frozenset[str] = frozenset()
        best_score = (0.0, 0)
        for group in groups:
            extra = group - kept
            if not extra or len(extra) > MAX_BUNDLE_RULES - len(kept) or sum(sizes[k] for k in extra) > remaining:
                continue
            gain = len({row_id for k in extra for row_id in hits[k] if row_id not in covered})
            score = (gain / len(extra), gain)
            if score > best_score:
                best, best_score = extra, score
        if not best:
            break
        kept.update(best)
        for key in best:
            covered.update(hits[key])
            remaining -= sizes[key]
    return {key: package for key, package in eligible.items() if key in kept}


def _check_combined(
    client: BashguardClient, test: Corpus, selected: dict[str, Package], expected_hits: dict[str, set[str]],
) -> tuple[EvaluationReceipt, tuple[str, ...]]:
    receipt = evaluate_corpus(client, freeze_learned_bundle(tuple(selected.values())), test)
    missing = tuple(
        hit.rule_id for hit in receipt.hit_sets if expected_hits[hit.rule_id] != set(hit.row_ids)
    )
    return receipt, missing


def verify_rules(
    client: BashguardClient, test: Corpus, constructions: tuple[Construction, ...], dedup: ConstructionDedup,
    *, grader: RuleAgent, non_deny_controls: tuple[str, ...] = (),
) -> Finalization:
    if dedup.construction_digests != construction_digests(constructions):
        raise IntegrityError("Deduplication does not match the selected constructions; rerun rules-finalize")
    drafts: list[tuple[Requirement, tuple[Package, ...]]] = []
    for build in constructions:
        decisions = {decision.requirement_id: decision for decision in build.decisions}
        for req in build.capture.requirements:
            packages = (
                tuple(c.package for c in decisions[req.id].candidates)
                if req.receipt.status == "verified" and req.decision.action != "allow" else ()
            )
            drafts.append((req, packages))
    return finalize_requirement_packages(
        client, test, tuple(drafts), grader=grader, manifest=dedup, non_deny_controls=non_deny_controls,
    )


def finalize_requirement_packages(
    client: BashguardClient, test: Corpus, drafts: tuple[tuple[Requirement, tuple[Package, ...]], ...],
    *, grader: RuleAgent, manifest: ConstructionDedup | None = None, non_deny_controls: tuple[str, ...] = (),
) -> Finalization:
    """Replay typed, test-grounded drafts locally or from a partitioned construction."""
    if test.split != "test":
        raise IntegrityError("Requirement finalization requires pinned test")
    controls = tuple(Fixture(command=command, expected=_OTHER) for command in non_deny_controls)
    if controls:
        inputs = tuple(EvaluationInput(id=f"non-deny:{i}", command=f.command) for i, f in enumerate(controls))
        for row in client.analyze(inputs):
            if row.error or row.analysis is None:
                raise IntegrityError(f"Invalid registered non-deny control: {row.id}")
    analyses = analyze_test(client, test)
    input_errors = {rid: row.error for rid, row in analyses.items() if row.error is not None and not row.parser_rejected}
    rejected = tuple(rid for rid, row in analyses.items() if row.parser_rejected)
    reviews: dict[tuple[str, Digest], Review] = {}
    ledger: list[RequirementCheck] = []
    selected: dict[str, Package] = {}
    hits: dict[str, set[str]] = {}
    accepted_signatures: dict[str, str] = {}
    groups: list[frozenset[str]] = []
    seen_rule_ids: set[str] = set()
    for requirement, proposals in drafts:
        if verify_requirement(test, analyses, requirement) != requirement.receipt:
            raise IntegrityError(f"Requirement evidence no longer agrees with pinned test: {requirement.id}")
        if requirement.receipt.status != "verified" or requirement.decision.action == "allow":
            ledger.append(RequirementCheck(requirement_id=requirement.id, status="unverified"))
            continue
        if not proposals:
            ledger.append(RequirementCheck(requirement_id=requirement.id, status="unimplemented"))
            continue
        packages: list[Package] = []
        results: list[RuleCheck] = []
        for draft in proposals:
            package = _effective_package(draft, requirement)
            if package.rule.id in seen_rule_ids:
                raise IntegrityError(f"Duplicate constructed rule ID: {package.rule.id}")
            seen_rule_ids.add(package.rule.id)
            signature = _package_signature(package)
            if manifest is not None and manifest.signatures.get(package.rule.id) != signature:
                raise IntegrityError(f"Deduplication signature differs for {package.rule.id}")
            key = requirement.id, signature
            if key not in reviews:
                reviews[key] = grade_rule(grader, requirement, package)
            review = reviews[key]
            if review.grade is not None:
                tests = package.tests + review.grade.fixtures(package.rule.labels)
                package = package.model_copy(update={"tests": tests})
            packages.append(package)
            results.append(_check_rule(package, requirement, test, client, analyses, controls, review))
        checks = tuple(results)
        passed = tuple((p, check) for p, check in zip(packages, checks, strict=True) if check.diagnostic is None)
        covered = {row_id for _, check in passed for row_id in check.hit_ids}
        missing = tuple(row_id for row_id in requirement.receipt.positive_ids if row_id not in covered)
        ledger.append(RequirementCheck(
            requirement_id=requirement.id, status="rejected" if missing else "accepted", checks=checks,
            missing_ids=missing,
        ))
        if missing:
            continue
        group: set[str] = set()
        for package, check in passed:
            rule_id = package.rule.id
            assert check.review is not None and check.review.grade is not None
            cases = check.review.grade.fixtures(package.rule.labels)
            # A fixed, operand-free form can have the same positive in both suites.
            package = package.model_copy(update={"tests": tuple(t for t in package.tests if t not in cases) + cases})
            signature = _package_signature(package)
            if signature not in accepted_signatures:
                accepted_signatures[signature] = rule_id
                selected[rule_id] = package
                hits[rule_id] = set(check.hit_ids)
            group.add(accepted_signatures[signature])
        groups.append(frozenset(group))
    fitted = _fit_bundle(selected, hits, groups)
    combined, missing = _check_combined(client, test, fitted, hits)
    return Finalization(
        packages=tuple(fitted.values()), evidence=FinalizationEvidence(
            input_errors=input_errors, rejected_inputs=rejected, requirements=tuple(ledger),
            combined=combined, missing_rule_ids=missing,
            deferred_rule_ids=tuple(key for key in selected if key not in fitted),
        ),
    )
