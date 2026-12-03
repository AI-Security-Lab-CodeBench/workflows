from dataclasses import dataclass
from hashlib import sha256
from typing import Final, Literal

from codebench_pipeline.models import Digest
from codebench_pipeline.rules_capture_facts import AnalysisRow, allow_shape
from codebench_pipeline.rules_construction import (
    Construction,
    direct_pipeline_contrasts,
    requires_direct_pipeline,
)
from codebench_pipeline.rules_contracts import (
    Category,
    Diagnostic,
    EvaluatedRow,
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
from codebench_pipeline.rules_patterns import Requirement, analyze_train, verify_requirement
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact

FINALIZATION_POLICY_VERSION: Final = 2
_OTHER = Other()

class RuleCheck(ConfigArtifact):
    rule_id: str
    hit_ids: tuple[str, ...] = ()
    wrong_ids: tuple[str, ...] = ()
    error_ids: tuple[str, ...] = ()
    diagnostic: Diagnostic | None = None
    receipt: EvaluationReceipt | None = None


class RequirementCheck(ConfigArtifact):
    requirement_id: str
    status: Literal["unverified", "unimplemented", "rejected", "accepted"]
    checks: tuple[RuleCheck, ...] = ()
    missing_ids: tuple[str, ...] = ()


class FinalizationEvidence(ConfigArtifact):
    input_errors: dict[str, Diagnostic]
    requirements: tuple[RequirementCheck, ...]
    combined: EvaluationReceipt
    missing_rule_ids: tuple[str, ...]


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
            and not _replay_errors(self.evidence.combined, self.evidence.input_errors)
            and not any(row.rule_ids and not row.passed for row in self.evidence.combined.rows)
            and not any(check.error_ids for req in self.evidence.requirements for check in req.checks)
        )


def _is_reproduced_input_error(row: EvaluatedRow, input_errors: dict[str, Diagnostic]) -> bool:
    return (
        (preflight := input_errors.get(row.id)) is not None
        and preflight.code == "invalid_command" and preflight.phase == "analyze"
        and row.error is not None and row.error.code == "invalid_command" and row.error.field == "command"
        and row.reasons == ("parse_error",) and not row.rule_ids
    )


def _replay_errors(receipt: EvaluationReceipt, input_errors: dict[str, Diagnostic]) -> tuple[str, ...]:
    return tuple(
        row.id for row in receipt.rows
        if (row.id in input_errors or row.error is not None) and not _is_reproduced_input_error(row, input_errors)
    )


def _check_rule(
    package: Package, requirement: Requirement, train: Corpus, client: BashguardClient,
    analyses: dict[str, AnalysisRow], input_errors: dict[str, Diagnostic], controls: tuple[Fixture, ...],
) -> RuleCheck:
    rule = package.rule
    support = frozenset(requirement.receipt.positive_ids)
    receipt: EvaluationReceipt | None = None
    hit_ids: tuple[str, ...] = ()
    wrong_ids: tuple[str, ...] = ()
    error_ids: tuple[str, ...] = ()
    try:
        if (
            rule.labels != requirement.decision or not rule.capture_guarded
            or not set(rule.sources).issubset(train.sources_for(requirement.decision.category))
            or any(test.expected not in (rule.labels, _OTHER) for test in package.tests)
            or not any(test.expected == rule.labels for test in package.tests)
            or not any(test.expected == _OTHER for test in package.tests)
        ):
            raise EvaluationError(Diagnostic(code="requirement_contract", message="Package differs from its requirement"))
        if requires_direct_pipeline(requirement):
            positives = tuple(test.command for test in package.tests if test.expected == rule.labels)
            negative = {test.command for test in package.tests if test.expected == _OTHER}
            if not set(direct_pipeline_contrasts(positives)).issubset(negative):
                raise EvaluationError(Diagnostic(
                    code="requirement_contract", message="Direct pipeline package lacks statement-boundary fixtures",
                ))
        if rule.labels.action == "allow":
            seen = {
                allow_shape(analyses[row_id]) for row_id in support if row_id in analyses
            }
            if (
                rule.scope != "simple" or not rule.capture_allow_shapes
                or not set(rule.capture_allow_shapes).issubset(seen)
            ):
                raise EvaluationError(Diagnostic(
                    code="unsupported_allow_shape", message="An allow fixture shape was not observed in train support",
                ))
        replay_package = package
        if controls and rule.labels.action == "deny":
            replay_package = package.model_copy(update={"tests": package.tests + controls})
        receipt = evaluate_package(client, replay_package, train)
        hit_ids = tuple(row.id for row in receipt.rows if rule.id in row.rule_ids)
        wrong_ids = tuple(row.id for row in receipt.rows if row.rule_ids and (not row.passed or row.id not in support))
        error_ids = _replay_errors(receipt, input_errors) + tuple(row.id for row in receipt.fixtures if row.error)
        if any(not row.passed for row in receipt.fixtures[len(package.tests):]):
            raise EvaluationError(Diagnostic(code="non_deny_control", message="Deny rule failed a registered control"))
        if not receipt.fixtures_passed:
            raise EvaluationError(Diagnostic(code="fixture_mismatch", message="A native classification fixture failed"))
        if wrong_ids or error_ids or not hit_ids:
            raise EvaluationError(Diagnostic(
                code="train_regression", message="Candidate must hit reviewed support only, without evaluator errors",
            ))
        require_filename_invariance(client, package, receipt, analyses)
    except EvaluationError as error:
        if error.diagnostic.code not in {
            "requirement_contract", "unsupported_allow_shape", "fixture_mismatch", "train_regression", "filename_overfit", "non_deny_control",
        }:
            raise
        return RuleCheck(
            rule_id=rule.id, receipt=receipt, hit_ids=hit_ids, wrong_ids=wrong_ids,
            error_ids=error_ids, diagnostic=error.diagnostic,
        )
    return RuleCheck(rule_id=rule.id, receipt=receipt, hit_ids=hit_ids)


def _check_combined(
    client: BashguardClient, train: Corpus, selected: dict[str, Package], expected_hits: dict[str, set[str]],
) -> tuple[EvaluationReceipt, tuple[str, ...]]:
    receipt = evaluate_corpus(client, freeze_learned_bundle(tuple(selected.values())), train)
    missing = tuple(
        hit.rule_id for hit in receipt.hit_sets if not expected_hits[hit.rule_id].issubset(hit.row_ids)
    )
    return receipt, missing


def verify_rules(
    client: BashguardClient, train: Corpus, constructions: tuple[Construction, ...], dedup: ConstructionDedup,
    *, non_deny_controls: tuple[str, ...] = (),
) -> Finalization:
    if dedup.construction_digests != construction_digests(constructions):
        raise IntegrityError("Deduplication does not match the selected constructions; rerun rules-finalize")
    drafts: list[tuple[Requirement, tuple[Package, ...]]] = []
    for build in constructions:
        decisions = {decision.requirement_id: decision for decision in build.decisions}
        for req in build.capture.requirements:
            packages = tuple(c.package for c in decisions[req.id].candidates) if req.receipt.status == "verified" else ()
            drafts.append((req, packages))
    return finalize_requirement_packages(client, train, tuple(drafts), manifest=dedup, non_deny_controls=non_deny_controls)


def finalize_requirement_packages(
    client: BashguardClient, train: Corpus, drafts: tuple[tuple[Requirement, tuple[Package, ...]], ...],
    *, manifest: ConstructionDedup | None = None, non_deny_controls: tuple[str, ...] = (),
) -> Finalization:
    """Replay typed, train-grounded drafts locally or from a partitioned construction."""
    if train.split != "train":
        raise IntegrityError("Requirement finalization requires pinned train")
    controls = tuple(Fixture(command=command, expected=_OTHER) for command in non_deny_controls)
    if controls:
        inputs = tuple(EvaluationInput(id=f"non-deny:{i}", command=f.command) for i, f in enumerate(controls))
        for row in client.analyze(inputs):
            if row.error or row.analysis is None:
                raise IntegrityError(f"Invalid registered non-deny control: {row.id}")
    analyses = analyze_train(client, train)
    input_errors = {row_id: row.error for row_id, row in analyses.items() if row.error is not None}
    ledger: list[RequirementCheck] = []
    selected: dict[str, Package] = {}
    hits: dict[str, set[str]] = {}
    accepted_signatures: set[str] = set()
    seen_rule_ids: set[str] = set()
    for requirement, proposals in drafts:
        if verify_requirement(train, analyses, requirement) != requirement.receipt:
            raise IntegrityError(f"Requirement evidence no longer agrees with pinned train: {requirement.id}")
        if requirement.receipt.status != "verified":
            ledger.append(RequirementCheck(requirement_id=requirement.id, status="unverified"))
            continue
        if not proposals:
            ledger.append(RequirementCheck(requirement_id=requirement.id, status="unimplemented"))
            continue
        packages = tuple(_effective_package(package, requirement) for package in proposals)
        for package in packages:
            if package.rule.id in seen_rule_ids:
                raise IntegrityError(f"Duplicate constructed rule ID: {package.rule.id}")
            seen_rule_ids.add(package.rule.id)
        checks = tuple(_check_rule(package, requirement, train, client, analyses, input_errors, controls) for package in packages)
        passed = tuple((p, check) for p, check in zip(packages, checks, strict=True) if check.diagnostic is None)
        covered = {row_id for _, check in passed for row_id in check.hit_ids}
        missing = tuple(row_id for row_id in requirement.receipt.positive_ids if row_id not in covered)
        ledger.append(RequirementCheck(
            requirement_id=requirement.id, status="rejected" if missing else "accepted", checks=checks,
            missing_ids=missing,
        ))
        if missing:
            continue
        for package, check in passed:
            rule_id = package.rule.id
            signature = _package_signature(package)
            if manifest is not None and manifest.signatures.get(rule_id) != signature:
                raise IntegrityError(f"Deduplication signature differs for {rule_id}")
            if signature not in accepted_signatures:
                accepted_signatures.add(signature)
                selected[rule_id] = package
                hits[rule_id] = set(check.hit_ids)
    combined, missing = _check_combined(client, train, selected, hits)
    return Finalization(
        packages=tuple(selected.values()), evidence=FinalizationEvidence(
            input_errors=input_errors, requirements=tuple(ledger), combined=combined, missing_rule_ids=missing,
        ),
    )
