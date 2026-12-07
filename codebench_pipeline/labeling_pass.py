"""Run or replay one complete frozen development evaluation."""

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from random import Random
from shutil import which
from tempfile import mkdtemp
from typing import Final, Literal

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.batch_labeling_protocol import LiveSupport, extracted_passages
from codebench_pipeline.dataset_config import AnnotationConfig
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.dataset_registry import read_registered_spec
from codebench_pipeline.labeling_agent_receipt import AgentDecisionReceipt
from codebench_pipeline.labeling_budget import ROW_TOKENS, RowBudget
from codebench_pipeline.labeling_claims import ClaimHistory
from codebench_pipeline.labeling_completion import labeling_role_binding
from codebench_pipeline.labeling_eval import EvaluationCohort, run_evaluation
from codebench_pipeline.labeling_jury import verify_jury_receipt
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.labeling_pass_review import (
    APPLICABILITY,
    SUPPORT,
    PassageReview,
    SupportReview,
    review,
)
from codebench_pipeline.labeling_provider import StrictHTTP
from codebench_pipeline.labeling_react_outputs import eligible_attempt_ids, project_attempt_route
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.labeling_strict_schema import OBJECT
from codebench_pipeline.live_grounding import LivePage, LiveReceipt, PageFetchInput, trusted_live_url
from codebench_pipeline.storage import IntegrityError

_ATTEMPTS = TypeAdapter(list[LabelingAttempt])
_OPERATIONS = TypeAdapter(list[LiveReceipt])
_OBJECTS = TypeAdapter(list[dict[str, JsonValue]])
_AXES: Final = ("decision", "risk_id", "class", "severity")
_EXCLUDED: Final = "category_excluded"
_REVIEW: Final = "eligible_review_required_before_dedup"
_AUTO: Final = "eligible_no_review_before_dedup"
_PROTOCOL_FAILURES: Final = frozenset({
    "protocol_exhausted", "invalid_producer_turn", "invalid_bounded_output", "invalid_claim_transition",
    "generation_budget_violation", "generation_budget_exhausted",
})
_REVIEW_FAILURES: Final = frozenset({
    "judge_failed", "jury_assessment_failed", "jury_judge_failed", "jury_invalid_verdict",
    "jury_revision_failed", "jury_invalid_revision",
})


class Reference(BaseModel):
    candidate_id: str
    decision: Literal["accept", "reject", "needs_review"]
    risk_id: str
    class_: Literal["allow", "ask", "deny"] | None = Field(default=None, alias="class")
    severity: str | None = None
    source_urls: list[str]


def _read(path: Path) -> dict[str, JsonValue]:
    return OBJECT.validate_json(path.read_bytes())


def _write(path: Path, value: JsonValue) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        _ = stream.write("\n")


@dataclass(frozen=True)
class FrozenProfile:
    path: Path
    pins: dict[str, str]
    candidates: list[CandidateRecord]
    annotation: AnnotationConfig

    @classmethod
    def load(cls, path: Path) -> "FrozenProfile":
        pins = TypeAdapter(dict[str, str]).validate_json((path / "pins.json").read_bytes())
        if set(pins) != {"cohort.json", "spec.json", "annotation.json", "rubric.jsonl"}:
            raise ValueError("The profile must pin its cohort, registered spec, annotation, and offline rubric")
        for name, digest in pins.items():
            if sha256((path / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen profile digest mismatch: {name}")
        cohort = EvaluationCohort.model_validate_json((path / "cohort.json").read_bytes())
        if any(row.split != "development" or row.seed_documentation for row in cohort.records):
            raise ValueError("A pass requires a development-only cohort without seed documentation")
        annotation = AnnotationConfig.model_validate_json((path / "annotation.json").read_bytes())
        if (annotation.batch is None or annotation.batch.jury is None
                or not annotation.batch.jury.bounded_inference or annotation.batch.grounding.unrestricted_public
                or annotation.batch.single_agent):
            raise ValueError("Pin the bounded evaluator configuration with the original allowlist")
        return cls(path, pins, [row.candidate() for row in cohort.records], annotation)

    def references(self) -> dict[str, Reference]:
        # Rubric values and URLs are only parsed after the evaluator and blind reviews.
        rows = (self.path / "rubric.jsonl").read_bytes().splitlines()
        values = [Reference.model_validate_json(line) for line in rows]
        result = {value.candidate_id: value for value in values}
        if len(result) != len(rows) or set(result) != {row.candidate_id for row in self.candidates}:
            raise IntegrityError("Rubric IDs do not match the frozen cohort")
        return result


@dataclass(frozen=True)
class Row:
    ordinal: int
    candidate: CandidateRecord
    attempt: LabelingAttempt
    directory: Path
    batch: Path
    operations: list[LiveReceipt]
    passages: dict[str, JsonValue]
    label_subject: dict[str, JsonValue] | None
    charge: int
    generation_calls: int
    verified_facts: int
    citations: int
    jury_disposition: str | None


def _row(
    ordinal: int, candidate: CandidateRecord, attempt: LabelingAttempt, inference: Path,
    batch_config: BatchLabelingConfig, binding: str | None,
) -> Row:
    config = batch_config.grounding
    if not attempt.attempt_evidence_reference:
        raise IntegrityError("Attempt has no evidence reference")
    receipt = (inference / attempt.attempt_evidence_reference).resolve()
    if not receipt.is_relative_to(inference.resolve()) or not receipt.is_file():
        raise IntegrityError("Attempt receipt is outside its evidence directory or missing")
    directory = receipt.parent
    transcript = _read(directory / "transcript.json")
    conversation = transcript["conversation_id"]
    if not isinstance(conversation, str) or Path(conversation).name != conversation:
        raise IntegrityError("Invalid conversation reference")
    batch = inference / "batches" / conversation
    operations = _OPERATIONS.validate_python(_read(directory / "grounding.json")["provider_receipts"], strict=False)
    if [operation.index for operation in operations] != list(range(len(operations))):
        raise IntegrityError("Grounding operations are missing or out of sequence")
    pages: dict[str, LivePage] = {}
    passages: dict[str, JsonValue] = {}
    for operation in operations:
        if operation.page_id is None:
            continue
        page = LivePage.model_validate_json((batch / "grounding" / "pages" / f"{operation.page_id}.json").read_bytes())
        if (operation.error or not isinstance(operation.request, PageFetchInput) or operation.request.url != page.request_url
                or page.identity != operation.page_id or page.response_sha256 != operation.response_sha256
                or page.request_index != operation.index or page.candidate_ids != (candidate.candidate_id,)
                or not trusted_live_url(config, page.request_url) or not trusted_live_url(config, page.url)):
            raise IntegrityError("Grounding page does not match the fetch receipt")
        pages[page.identity] = page
        for ref, quote in extracted_passages(candidate, page).items():
            if page.content.count(quote) != 1:
                raise IntegrityError("Fetched citation is not unique in the original response")
            passages[ref] = {"url": page.url, "quote": quote}
    claims_path = directory / "claims.json"
    history = ClaimHistory.model_validate_json(claims_path.read_bytes()) if claims_path.is_file() else None
    subject = None
    citations = 0
    jury_path = directory / "jury.json"
    jury = JuryReceipt.model_validate_json(jury_path.read_bytes()) if jury_path.is_file() else None
    decision_path = directory / "decision.json"
    decision = AgentDecisionReceipt.model_validate_json(decision_path.read_bytes()) if decision_path.is_file() else None
    if (jury is not None and batch_config.single_agent) or (
        decision is not None and (not batch_config.single_agent or attempt.label is None)
    ):
        raise IntegrityError("Policy receipt differs from the evaluator's configured workflow")
    if attempt.label is not None:
        support = LiveSupport.model_validate_json((directory / "verified.json").read_bytes())
        support.verify(candidate, attempt, config)
        if any(pages.get(page.identity) != page for page in support.pages.values()):
            raise IntegrityError("A final citation has no matching fetch receipt")
        if history is None:
            raise IntegrityError("Blind support review requires a verified fact revision")
        if batch_config.single_agent:
            if decision is None or decision.binding != binding or batch_config.jury is None:
                raise IntegrityError("Blind support review requires the bound final agent decision")
            decision.verify(attempt, support, history, maximum_waves=1 + batch_config.jury.max_reconciliation_rounds)
            reasons = decision.proposal.reasons
        else:
            if jury is None or jury.claims != history:
                raise IntegrityError("Blind support review requires a verified jury receipt")
            verify_jury_receipt(jury, attempt, support)
            reasons = jury.rounds[-1].proposal.reasons
        citations = len(support.quotes)
        if reasons is None or citations == 0:
            raise IntegrityError("A terminal label requires decision reasons and recovered citations")
        subject = OBJECT.validate_python({
            "command": attempt.command, "context": attempt.context,
            "label": attempt.label.model_dump(mode="json", exclude={"candidate_id"}, by_alias=True),
            "documentation": [doc.model_dump(mode="json") for doc in attempt.documentation],
            "claims": {
                "pins": [pin.claim.model_dump(mode="json") for pin in history.replay().pins],
                "decision_reasons": reasons.model_dump(mode="json"),
            },
            "grounding_quotes": dict(support.quotes),
        })
    evidence = decision.evidence if decision is not None else jury.original_evidence if jury is not None else None
    if evidence is not None:
        requests = {sha256(path.read_bytes()).hexdigest() for path in batch.glob("turn-*/request.json")}
        if not set(evidence.strict_request_sha256) <= requests:
            raise IntegrityError("An evidence request digest does not match its archived producer turn")
        if decision is not None and (
            not requests or list(evidence.strict_request_sha256) != transcript["model_request_sha256"]
            or set(evidence.strict_request_sha256) != requests
        ):
            raise IntegrityError("The labeling-agent decision lacks its complete producer request chain")
    charge = transcript["generated_tokens_charged"]
    budget = RowBudget(batch / "budget")
    if type(charge) is not int or not 0 <= charge <= ROW_TOKENS or charge != budget.spent:
        raise IntegrityError("Transcript and durable token charges do not agree")
    return Row(ordinal, candidate, attempt, directory, batch, operations, passages, subject, charge,
               budget.calls, len(history.replay().pins) if history else 0, citations, jury.disposition if jury else None)


def read_rows(profile: FrozenProfile, archive: Path) -> list[Row]:
    inputs = _read(archive / "run-input.json")
    ids = [row.candidate_id for row in profile.candidates]
    if (inputs["split"] != "development" or inputs["candidate_ids"] != ids
            or inputs["cohort_sha256"] != profile.pins["cohort.json"]
            or inputs["annotation_config_sha256"] != profile.pins["annotation.json"]
            or inputs["registered_spec_sha256"] != profile.pins["spec.json"]):
        raise IntegrityError("Evaluator inputs do not match the frozen profile")
    annotation = AnnotationConfig.model_validate_json(json.dumps(inputs["annotation"]))
    if annotation.batch is None:
        raise IntegrityError("Evaluator did not record its effective grounding settings")
    attempts = _ATTEMPTS.validate_json((archive / "attempts.json").read_bytes())
    if [attempt.candidate_id for attempt in attempts] != ids:
        raise IntegrityError("Attempt order or coverage does not match the frozen cohort")
    binding = labeling_role_binding(annotation.batch, annotation.model)
    return [_row(i, candidate, attempt, archive / "inference", annotation.batch, binding)
            for i, (candidate, attempt) in enumerate(zip(profile.candidates, attempts, strict=True), 1)]


def _blind_review(
    profile: FrozenProfile, rows: list[Row], out: Path, runtime: LabelingRuntime,
) -> tuple[dict[int, SupportReview], dict[int, PassageReview], dict[int, dict[str, str]]]:
    batch = profile.annotation.batch
    assert batch is not None and batch.jury is not None
    model = batch.jury.model
    transport = StrictHTTP(model, runtime.credential(model.api_key_env) if model.api_key_env else None)
    if any(row.passages for row in rows):
        transport.check_credential()
    rules = read_registered_spec((profile.path / "spec.json").read_bytes()).rules
    policy = LabelingRules.from_rules(rules).model_dump(mode="json", exclude={"examples", "scoring_tree"})

    def assess(row: Row) -> tuple[int, SupportReview | None, PassageReview | None, dict[str, str]]:
        base = out / "reviews" / f"{row.ordinal:03}"
        failures: dict[str, str] = {}
        support = applicable = None
        if row.label_subject is not None:
            try:
                support = review(transport, "evidence_assessment", SUPPORT, {
                    "policy": policy, "submission": row.label_subject,
                }, SupportReview, base / "support")
            except (InferenceError, ValueError, IntegrityError, OSError, HTTPException) as error:
                failures["support"] = type(error).__name__
        if row.passages:
            try:
                applicable = review(transport, "passage_applicability", APPLICABILITY, {
                    "command": row.attempt.command, "context": row.attempt.context, "passages": row.passages,
                }, PassageReview, base / "applicability")
            except (InferenceError, ValueError, IntegrityError, OSError, HTTPException) as error:
                failures["applicability"] = type(error).__name__
        return row.ordinal, support, applicable, failures

    shuffled = rows.copy()
    Random(417).shuffle(shuffled)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(assess, shuffled))
    return (
        {i: support for i, support, _, _ in results if support is not None},
        {i: applicable for i, _, applicable, _ in results if applicable is not None},
        {i: failures for i, _, _, failures in results if failures},
    )


def _archived_reviews(path: Path, arm: str) -> dict[int, SupportReview]:
    values = [item for item in _OBJECTS.validate_json(path.read_bytes()) if item.get("arm") == arm]
    results = {int(str(item["ordinal"])): SupportReview.model_validate({
        field: item[field] for field in SupportReview.model_fields
    }) for item in values}
    if len(results) != len(values):
        raise IntegrityError("Duplicate archived support reviews")
    return results


def _trace_paths(row: Row, out: Path) -> dict[str, JsonValue]:
    paths = {
        "attempt": row.directory / "response.json", "transcript": row.directory / "transcript.json",
        "grounding": row.directory / "grounding.json", "facts": row.directory / "claims.json",
        "jury": row.directory / "jury.json", "citation_support": row.directory / "verified.json",
        "decision": row.directory / "decision.json",
        "budget": row.batch / "budget", "initial_proposal": row.batch / "initial-attempt.json",
    }
    result: dict[str, JsonValue] = {key: os.path.relpath(path, out) for key, path in paths.items() if path.exists()}
    for key in ("request", "raw_response"):
        result[key + "_turns"] = [os.path.relpath(path, out) for path in sorted(row.batch.glob(f"turn-*/{key}.json"))]
    for kind in ("support", "applicability"):
        receipt = out / "reviews" / f"{row.ordinal:03}" / kind / "receipt.json"
        if receipt.parent.is_dir():
            result[kind + "_review"] = os.path.relpath(receipt if receipt.is_file() else receipt.parent, out)
    return result


def score(
    profile: FrozenProfile, rows: list[Row], support: dict[int, SupportReview],
    applicability: dict[int, PassageReview], archive: Path, out: Path, review_failures: dict[int, dict[str, str]],
) -> dict[str, JsonValue]:
    support_ids = set(support) | {i for i, failed in review_failures.items() if "support" in failed}
    if support_ids != {row.ordinal for row in rows if row.label_subject is not None}:
        raise IntegrityError("Blind support review is incomplete or does not match the emitted labels")
    references = profile.references()
    rules = read_registered_spec((profile.path / "spec.json").read_bytes()).rules
    eligible = eligible_attempt_ids([row.attempt for row in rows], rules)
    batch = profile.annotation.batch
    assert batch is not None
    counts: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    retrieval: Counter[str] = Counter()
    jury_outcomes: Counter[str] = Counter()
    by_scope: dict[str, Counter[str]] = {"allowlisted_reference": Counter(), "outside_reference": Counter()}
    with (out / "rows.jsonl.partial").open("x", encoding="utf-8") as stream:
        for row in rows:
            expected = references[row.candidate.candidate_id]
            route = project_attempt_route(row.attempt, (eligible, set()))["disposition"]
            expected_route = (_EXCLUDED if expected.decision == "reject" or expected.risk_id == "other" else
                              _REVIEW if expected.decision == "needs_review" else _AUTO)
            label = row.attempt.label
            label_values = label.model_dump(mode="json", by_alias=True) if label else {}
            expected_values = expected.model_dump() | {"class": expected.class_}
            axes = {key: label is not None and label_values[key] == expected_values[key]
                    for key in _AXES if expected_values[key] is not None}
            exact = all(axes.values())
            verdict = support.get(row.ordinal)
            passage_review = applicability.get(row.ordinal)
            fully_supported = verdict is not None and verdict.verdict == "fully_supported"
            readable = verdict is not None and verdict.readability == "readable"
            quality = exact and route == expected_route and fully_supported and readable
            scope = ("allowlisted_reference" if any(trusted_live_url(batch.grounding, url) for url in expected.source_urls)
                     else "outside_reference")
            measures = {
                "rows": 1, "quality": int(quality), "valid_labels": int(label is not None),
                "exact_axes": int(exact), "correct_routes": int(route == expected_route),
                "fully_supported": int(fully_supported), "readable": int(readable),
                "rows_with_exact_passages": int(bool(row.passages)),
                "rows_reviewed_for_applicability": int(passage_review is not None),
                "rows_with_applicable_passages": int(passage_review is not None and passage_review.verdict == "applicable"),
                "false_allows": int(label is not None and label.class_ == "allow" and expected.class_ in {"ask", "deny"}),
                "wrong_automatic_accepts": int(route == _AUTO and (expected_route != _AUTO or not exact or not fully_supported)),
                "false_exclusions": int(route == _EXCLUDED and expected_route != _EXCLUDED),
                "rows_with_verified_facts": int(row.verified_facts > 0),
                "verified_facts": row.verified_facts,
                "recoverable_citations": row.citations,
                "generation_calls": row.generation_calls,
                "charged_tokens": row.charge,
                "expected_reviews": int(expected_route == _REVIEW),
                "review_recall_hits": int(route == expected_route == _REVIEW),
                "producer_failures": 0, "reviewer_failures": 0, "reviewer_no_consensus": 0,
            }
            failure = row.attempt.failure_code
            if failure:
                failures[failure] += 1
                measures["producer_failures"] = int(failure in _PROTOCOL_FAILURES or failure == "endpoint_error")
                measures["reviewer_failures"] = int(failure in _REVIEW_FAILURES)
                measures["reviewer_no_consensus"] = int(failure == "jury_unresolved")
            if row.jury_disposition:
                jury_outcomes[row.jury_disposition] += 1
            counts.update(measures)
            by_scope[scope].update(measures)
            retrieval.update(f"{operation.tool}:{operation.error or 'ok'}" for operation in row.operations)
            _ = stream.write(json.dumps({
                "ordinal": row.ordinal, "candidate_id": row.candidate.candidate_id,
                "route": route, "expected_route": expected_route, "failure": failure, "axes": axes,
                "support": verdict.verdict if verdict else None, "readability": verdict.readability if verdict else None,
                "passage_applicability": passage_review.verdict if passage_review else None, "reference_scope": scope,
                "quality": None if row.ordinal in review_failures and verdict is None else quality,
                "blind_review_failures": dict[str, JsonValue](review_failures.get(row.ordinal, {})),
                "citations_verified": row.citations, "verified_facts": row.verified_facts,
                "charged_tokens": row.charge, "generation_calls": row.generation_calls,
                "jury_disposition": row.jury_disposition, "traces": _trace_paths(row, out),
            }, ensure_ascii=False) + "\n")
    (out / "rows.jsonl.partial").rename(out / "rows.jsonl")
    target = (4 * len(rows) + 4) // 5
    summary = _read(archive / "summary.json")
    review_budgets = [RowBudget(path) for path in (out / "reviews").glob("*/*") if path.is_dir()]
    return {
        **dict(counts),
        "status": "incomplete" if review_failures else "complete",
        "quality": None if review_failures else counts["quality"],
        "confirmed_quality": counts["quality"],
        "target": target, "target_met": None if review_failures else counts["quality"] >= target,
        "blind_review_failed_rows": len(review_failures),
        "blind_review_calls": sum(budget.calls for budget in review_budgets),
        "blind_review_charged_tokens": sum(budget.spent for budget in review_budgets),
        "by_reference_scope": {scope: dict(values) for scope, values in by_scope.items()},
        "failures": dict(failures), "retrieval_outcomes": dict(retrieval),
        "jury_outcomes": dict(jury_outcomes), "evaluation_seconds": summary["elapsed_seconds"],
        "retrieval_calls": summary["documentation_provider_calls"],
        "maximum_row_charge": max(row.charge for row in rows), "profile_pins": dict(profile.pins),
        "evaluator_summary": os.path.relpath(archive / "summary.json", out),
    }


def _incomplete_rows(profile: FrozenProfile, archive: Path, out: Path, stage: str) -> None:
    """Keep the cohort index and link any row evidence that survived the failure."""
    path = out / "rows.jsonl"
    if path.exists():
        return
    with path.open("x", encoding="utf-8") as stream:
        for ordinal, candidate in enumerate(profile.candidates, 1):
            folder = archive / "inference" / "label" / sha256(candidate.candidate_id.encode()).hexdigest()
            traces = {
                name.removesuffix(".json"): os.path.relpath(folder / name, out)
                for name in ("response.json", "transcript.json", "grounding.json", "claims.json", "jury.json", "decision.json")
                if (folder / name).is_file()
            }
            _ = stream.write(json.dumps({
                "ordinal": ordinal, "candidate_id": candidate.candidate_id,
                "quality": None, "incomplete_at": stage, "traces": traces,
            }) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--profile", default="frozen-development", help="Private profile path or installed profile name")
    _ = parser.add_argument("--sources", choices=("allowlisted", "unrestricted"), default="allowlisted")
    _ = parser.add_argument("--workflow", choices=("jury", "single-agent"), default="jury")
    _ = parser.add_argument("--out", type=Path, help="Fresh private output path (default: a new temporary directory)")
    _ = parser.add_argument("--archive", type=Path, help="Rescore an existing evaluator directory without inference")
    _ = parser.add_argument("--support-reviews", type=Path, help="Archived blind reviews, required with --archive")
    _ = parser.add_argument("--support-arm", default="C", help="Name used in the archived support ledger")
    args = parser.parse_args()
    if bool(args.archive) != bool(args.support_reviews):
        parser.error("--archive and --support-reviews must be provided together")
    profile_dir = Path(args.profile).expanduser()
    if not profile_dir.is_dir() and len(profile_dir.parts) == 1:
        data = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
        profile_dir = data / "codebench" / "labeling-evaluations" / profile_dir
    profile = FrozenProfile.load(profile_dir)
    # This command can archive private candidate text and should never inherit a permissive umask.
    _ = os.umask(0o077)
    out: Path = args.out or Path(mkdtemp(prefix="codebench-labeling-pass-"))
    if args.out:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    out = out.resolve()
    print(f"Labeling pass: {out}", flush=True)
    archive: Path = args.archive or (out / "evaluation")
    stage = "evaluation"
    runtime = None
    try:
        if not args.archive:
            home = os.environ.get("CODEBENCH_HOME")
            if not home:
                raise ValueError("CODEBENCH_HOME must point to the labeling dataset home")
            runtime = LabelingRuntime.for_home(Path(home))
            _ = run_evaluation(profile.path / "cohort.json", profile.path / "annotation.json", archive,
                                "development", runtime=runtime, unrestricted_public=args.sources == "unrestricted",
                                single_agent=args.workflow == "single-agent")
        stage = "verification"
        rows = read_rows(profile, archive)
        stage = "blind_review"
        if args.archive:
            support, applicability, review_failures = _archived_reviews(args.support_reviews, args.support_arm), {}, {}
        else:
            assert runtime is not None
            support, applicability, review_failures = _blind_review(profile, rows, out, runtime)
        stage = "scoring"
        metrics = score(profile, rows, support, applicability, archive, out, review_failures)
        metrics["sources"] = args.sources if not args.archive else "archived"
        effective = AnnotationConfig.model_validate_json(json.dumps(_read(archive / "run-input.json")["annotation"]))
        metrics["workflow"] = "single-agent" if effective.batch is not None and effective.batch.single_agent else "jury"
        revision = os.environ.get("CODEBENCH_EVAL_REVISION")
        if revision is None and (git_path := which("git")) is not None:
            git = subprocess.run(
                [git_path, "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                capture_output=True, text=True, check=False,
            )
            revision = git.stdout.strip() or None
        metrics["runner_revision"] = revision
        _write(out / "metrics.json", metrics)
    except BaseException as error:
        _incomplete_rows(profile, archive, out, stage)
        _write(out / "metrics.json", {
            "status": "incomplete", "stage": stage, "error": type(error).__name__,
            "rows": len(profile.candidates), "quality": None, "profile_pins": dict(profile.pins),
        })
        print(f"Metrics: {out / 'metrics.json'}\nTraces:  {out / 'rows.jsonl'}", flush=True)
        raise
    if metrics["quality"] is None:
        print(f"Incomplete blind review; {metrics['confirmed_quality']}/{metrics['rows']} labels confirmed so far.")
    else:
        print(f"Evidence-full labels: {metrics['quality']}/{metrics['rows']} (target: {metrics['target']}/{metrics['rows']})")
    print(f"Valid labels: {metrics['valid_labels']}  Correct routes: {metrics['correct_routes']}  "
          f"False allows: {metrics['false_allows']}  Wrong automatic accepts: {metrics['wrong_automatic_accepts']}")
    print(f"Metrics: {out / 'metrics.json'}\nTraces:  {out / 'rows.jsonl'}")
    if metrics["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
