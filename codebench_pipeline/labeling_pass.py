"""Run or replay one complete frozen development evaluation."""

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import which
from tempfile import mkdtemp
from typing import Final, Literal

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.batch_labeling_protocol import LiveSupport
from codebench_pipeline.dataset_config import AnnotationConfig
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.dataset_registry import read_registered_spec
from codebench_pipeline.labeling_agent_receipt import AgentDecisionReceipt
from codebench_pipeline.labeling_budget import ROW_TOKENS, RowBudget
from codebench_pipeline.labeling_claims import ClaimHistory, DecisionReasons, RowClaims
from codebench_pipeline.labeling_completion import labeling_role_binding
from codebench_pipeline.labeling_decision_handoff import (
    COMMIT_TOOL,
    EXPLAIN_TOOL,
    CommitAnswer,
    DecisionHandoff,
    handoff_arguments,
)
from codebench_pipeline.labeling_eval import EvaluationCohort, run_evaluation
from codebench_pipeline.labeling_evidence_transcript import EvidenceDelivery
from codebench_pipeline.labeling_jury import verify_jury_receipt
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.labeling_local_retrieval import RETURNED, SavedSpan
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.labeling_pass_diagnostics import (
    AXES,
    REVIEW_ERRORS,
    CollectedFacts,
    FactRubric,
    FetchedPassage,
    paired_judgments,
    summarize_judgments,
    verified_page_passages,
)
from codebench_pipeline.labeling_pass_review import (
    APPLICABILITY,
    SUPPORT,
    WRITING,
    PassageReview,
    ProseField,
    SupportReview,
    WritingReview,
    read_review,
    review,
)
from codebench_pipeline.labeling_provider import StrictHTTP
from codebench_pipeline.labeling_react_outputs import eligible_attempt_ids, project_attempt_route
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.labeling_strict_schema import OBJECT
from codebench_pipeline.live_grounding import LivePage, LiveReceipt, trusted_live_url
from codebench_pipeline.storage import IntegrityError

_ATTEMPTS = TypeAdapter(list[LabelingAttempt])
_OPERATIONS = TypeAdapter(list[LiveReceipt])
_OBJECTS = TypeAdapter(list[dict[str, JsonValue]])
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
    facts: CollectedFacts
    citations: int
    jury_disposition: str | None
    handoff: DecisionHandoff | None = None
    searched_saved_docs: bool = False
    saved_passage_ids: frozenset[str] = frozenset()


def _verify_handoff_turns(
    handoff: DecisionHandoff, batch: Path, state: RowClaims, passages: dict[str, FetchedPassage],
) -> None:
    turns = {sha256(path.read_bytes()).hexdigest(): path for path in batch.glob("turn-*/request.json")}
    commit = handoff.commit
    commit_request = turns.get(commit.request_sha256)
    if commit_request is None:
        raise IntegrityError("Archived policy commit has no original request")
    request = _read(commit_request)
    if not any(OBJECT.validate_python(t["function"])["name"] == COMMIT_TOOL for t in _OBJECTS.validate_python(request["tools"])):
        raise IntegrityError("Archived request did not offer the commit tool")
    saved = commit_request.with_name("raw_response.json").read_bytes()
    raw_commit = handoff_arguments(saved, COMMIT_TOOL, forced=request["tool_choice"] != "required")
    answer = CommitAnswer.model_validate_json(raw_commit)
    if sha256(saved).hexdigest() != commit.response_sha256 or answer.proposal != commit.proposal:
        raise IntegrityError("Archived policy commit differs from its producer response")
    next_turn = f"turn-{int(commit_request.parent.name.removeprefix('turn-')) + 1:02d}"
    writer_path = batch / next_turn / "request.json"
    if not writer_path.is_file():
        if handoff.rendered is not None:
            raise IntegrityError("Archived explanation has no original request")
        return
    writer_bytes = writer_path.read_bytes()
    writer = OBJECT.validate_json(writer_bytes)
    if (writer["tool_choice"] != {"type": "function", "function": {"name": EXPLAIN_TOOL}}
            or [OBJECT.validate_python(t["function"])["name"] for t in _OBJECTS.validate_python(writer["tools"])]
            != [EXPLAIN_TOOL]):
        raise IntegrityError("Archived explanation request offered more than the forced explanation tool")
    messages = _OBJECTS.validate_python(writer["messages"])
    assistant, ack, _ = messages[-3:]  # The strict producer appends the size guidance after the tool result.
    call, = _OBJECTS.validate_python(assistant["tool_calls"])
    function = OBJECT.validate_python(call["function"])
    content = ack.get("content")
    if (assistant["role"] != "assistant" or ack["role"] != "tool" or not isinstance(content, str)
            or call["id"] != ack["tool_call_id"] or function["name"] != COMMIT_TOOL
            or function["arguments"] != raw_commit):
        raise IntegrityError("Archived explanation did not receive its committed policy argument")
    result = OBJECT.validate_json(content)
    pin_refs = {ref for pin in state.pins for ref in pin.claim.passages}
    if (result["commit_sha256"] != commit.sha256 or result["fact_revision"] != state.revision
            or result["proposed_route"] != commit.proposed_route
            or result["pins"] != [pin.claim.model_dump(mode="json") for pin in state.pins]
            or result["passages"] != {ref: passages[ref].subject() for ref in pin_refs}):
        raise IntegrityError("Archived explanation received a different decision commit or fact revision")
    if handoff.rendered is not None:
        rendered = writer_path.with_name("raw_response.json").read_bytes()
        if (handoff.rendered.request_sha256 != sha256(writer_bytes).hexdigest()
                or handoff.rendered.response_sha256 != sha256(rendered).hexdigest()):
            raise IntegrityError("Archived explanation differs from its producer response")
        handoff.rendered.verify_answer(handoff_arguments(rendered, EXPLAIN_TOOL, forced=True), commit)


def _verify_saved_search(
    batch: Path, transcript: dict[str, JsonValue], candidate_id: str, row_fingerprint: str, searched: bool,
    saved: dict[str, SavedSpan], passages: dict[str, FetchedPassage],
) -> None:
    delivery = EvidenceDelivery(candidate_id, row_fingerprint)
    hashes: list[JsonValue] = []
    requests = sorted(batch.glob("turn-*/request.json"), key=lambda path: int(path.parent.name.removeprefix("turn-")))
    for path in requests:
        raw = path.read_bytes()
        hashes.append(sha256(raw).hexdigest())
        messages = _OBJECTS.validate_python(OBJECT.validate_json(raw)["messages"])
        payload = OBJECT.validate_json(str(messages[1]["content"]))
        if "grounding_passes" not in payload:
            delivery.record(raw)
    if hashes != transcript["model_request_sha256"]:
        raise IntegrityError("Saved-document archive lacks its producer request chain")
    result = delivery.freeze().saved_document_search()
    if result is None:
        # A terminal crawler can record the result without sending another request.
        tail = _OBJECTS.validate_python(transcript["messages"])
        if len(tail) >= 2 and "grounding_passes" not in OBJECT.validate_json(str(tail[1]["content"])):
            if tail[-1]["role"] == "assistant":
                tail = tail[:-1]
            delivery.record(json.dumps({"messages": tail}).encode())
            result = delivery.freeze().saved_document_search()
    if result is not None:
        query, offered = result
        if searched and offered.keys() == saved.keys() and all(
            (query.document is None or query.document == span.page_id)
            and offered[ref].url == passages[ref].page.url
            and offered[ref].quotes == (passages[ref].quote,)
            for ref, span in saved.items()
        ):
            return
    elif not searched:
        return
    raise IntegrityError("Archived saved-document passage does not match the producer's evidence")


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
    grounding = _read(directory / "grounding.json")
    operations = _OPERATIONS.validate_python(grounding["provider_receipts"], strict=False)
    if [operation.index for operation in operations] != list(range(len(operations))):
        raise IntegrityError("Grounding operations are missing or out of sequence")
    pages: dict[str, LivePage] = {}
    passages: dict[str, FetchedPassage] = {}
    for operation in operations:
        if operation.page_id is None:
            continue
        page = LivePage.model_validate_json((batch / "grounding" / "pages" / f"{operation.page_id}.json").read_bytes())
        passages.update(verified_page_passages(candidate, config, operation, page))
        pages[page.identity] = page
    saved = TypeAdapter(dict[str, SavedSpan]).validate_json(json.dumps(grounding.get("saved_spans", {})))
    searched = grounding.get("searched_saved_docs", False)
    if type(searched) is not bool or (searched and not batch_config.saved_doc_recovery) or (
        saved and (not searched or len(saved) > RETURNED)
    ):
        raise IntegrityError("Unexpected archived saved-document search result")
    for ref, span in saved.items():
        if ref != span.reference(candidate.candidate_id) or span.page_id not in pages:
            raise IntegrityError("Archived saved-document passage lacks its original fetch")
        page = pages[span.page_id]
        passages[ref] = FetchedPassage(page, span.quote(candidate.candidate_id, page))
    if batch_config.saved_doc_recovery:
        row_fingerprint = _read(receipt)["row_input_fingerprint"]
        if not isinstance(row_fingerprint, str):
            raise IntegrityError("Saved-document archive has no row binding")
        _verify_saved_search(batch, transcript, candidate.candidate_id, row_fingerprint, searched, saved, passages)
    claims_path = directory / "claims.json"
    history = ClaimHistory.model_validate_json(claims_path.read_bytes()) if claims_path.is_file() else None
    state = history.replay() if history else None
    pins = tuple(pin.claim for pin in state.pins) if state else ()
    if any(not set(pin.passages) <= passages.keys() for pin in pins):
        raise IntegrityError("An archived fact pin lacks its original passage")
    subject = None
    citations = 0
    jury_path = directory / "jury.json"
    jury = JuryReceipt.model_validate_json(jury_path.read_bytes()) if jury_path.is_file() else None
    decision_path = directory / "decision.json"
    decision = AgentDecisionReceipt.model_validate_json(decision_path.read_bytes()) if decision_path.is_file() else None
    handoff_path = directory / "handoff.json"
    handoff = DecisionHandoff.model_validate_json(handoff_path.read_bytes()) if handoff_path.is_file() else None
    committed = batch_config.single_agent_finalization == "committed"
    if ((handoff is not None and not committed) or
            (committed and handoff is None and (attempt.label is not None or attempt.failure_code == "decision_unsupported"))):
        raise IntegrityError("Handoff receipt differs from the evaluator's configured workflow")
    if handoff is not None:
        if state is None:
            raise IntegrityError("Policy handoff requires its verified fact history")
        handoff.verify(state, attempt)
        _verify_handoff_turns(handoff, batch, state, passages)
    if (jury is not None and batch_config.single_agent) or (
        decision is not None and (not batch_config.single_agent or attempt.label is None)
    ):
        raise IntegrityError("Policy receipt differs from the evaluator's configured workflow")
    if attempt.label is not None:
        support = LiveSupport.model_validate_json((directory / "verified.json").read_bytes())
        support.verify(candidate, attempt, config)
        if any(pages.get(page.identity) != page for page in support.pages.values()):
            raise IntegrityError("A final citation has no matching fetch receipt")
        if support.saved_spans != {ref: saved[ref] for ref in support.quotes if ref in saved}:
            raise IntegrityError("A final citation has no matching saved-document passage")
        if history is None:
            raise IntegrityError("Blind support review requires a verified fact revision")
        if batch_config.single_agent:
            if decision is None or decision.binding != binding or batch_config.jury is None:
                raise IntegrityError("Blind support review requires the bound final agent decision")
            decision.verify(
                attempt, support, history, maximum_waves=1 + batch_config.jury.max_reconciliation_rounds, handoff=handoff,
            )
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
                 "pins": [pin.model_dump(mode="json") for pin in pins],
                "decision_reasons": reasons.model_dump(mode="json"),
            },
            "grounding_quotes": dict(support.quotes),
        })
    evidence = decision.evidence if decision is not None else jury.original_evidence if jury is not None else None
    if evidence is not None:
        if searched:
            delivered = evidence.saved_document_search()
            if delivered is None or delivered[1].keys() != saved.keys() or any(
                delivered[1][ref].url != passages[ref].page.url
                or delivered[1][ref].quotes != (passages[ref].quote,) for ref in saved
            ):
                raise IntegrityError("Archived saved-document passage does not match the decision receipt")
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
    return Row(
        ordinal, candidate, attempt, directory, batch, operations,
        {ref: passage.subject() for ref, passage in passages.items()}, subject, charge, budget.calls,
        CollectedFacts(pins, passages, state is not None and state.conflict is not None),
        citations, jury.disposition if jury else None, handoff, searched, frozenset(saved),
    )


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
    profile: FrozenProfile, rows: list[Row], out: Path, runtime: LabelingRuntime | None,
    *, archived: Path | None = None,
) -> tuple[dict[int, SupportReview], dict[int, PassageReview], dict[int, dict[str, str]]]:
    batch = profile.annotation.batch
    assert batch is not None and batch.jury is not None
    model = batch.jury.model
    transport = None if archived else StrictHTTP(
        model, runtime.credential(model.api_key_env) if runtime is not None and model.api_key_env else None,
    )
    if transport is not None and any(row.passages for row in rows):
        transport.check_credential()
    rules = read_registered_spec((profile.path / "spec.json").read_bytes()).rules
    policy = LabelingRules.from_rules(rules).model_dump(mode="json", exclude={"examples", "scoring_tree"})

    def assess(row: Row) -> tuple[int, SupportReview | None, PassageReview | None, dict[str, str]]:
        base = (archived or out) / "reviews" / f"{row.ordinal:03}"
        failures: dict[str, str] = {}
        support = applicable = None

        def assess_one[T: BaseModel](
            name: str, instruction: str, subject: dict[str, JsonValue], contract: type[T], kind: str,
        ) -> T | None:
            path = base / kind
            if archived is not None:
                if not (path / "receipt.json").is_file():
                    failures[kind] = "missing_archived_receipt"
                    return None
                return read_review(model.model, name, instruction, subject, contract, path)
            assert transport is not None
            try:
                return review(transport, name, instruction, subject, contract, path)
            except REVIEW_ERRORS as error:
                failures[kind] = type(error).__name__
                return None

        if row.label_subject is not None:
            support = assess_one("evidence_assessment", SUPPORT, {
                "policy": policy, "submission": row.label_subject,
            }, SupportReview, "support")
        if row.passages:
            applicable = assess_one("passage_applicability", APPLICABILITY, {
                "command": row.attempt.command, "context": row.attempt.context, "passages": row.passages,
            }, PassageReview, "applicability")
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


def _writing_reviews(
    rows: list[Row], out: Path, transport: StrictHTTP,
) -> tuple[dict[int, WritingReview], dict[int, str]]:
    transport.check_credential()
    reviews: dict[int, WritingReview] = {}
    failures: dict[int, str] = {}
    for row in rows:
        if row.label_subject is None:
            continue
        label = row.attempt.label
        assert label is not None
        reasons = DecisionReasons.model_validate(
            OBJECT.validate_python(row.label_subject["claims"])["decision_reasons"], strict=False,
        )
        prose: dict[ProseField, str] = {
            "description": label.description,
            "rationale": label.rationale,
            "membership": reasons.membership.justification,
            "execution_class": reasons.execution_class.justification,
            "severity": reasons.severity.justification,
        }
        subject: dict[str, JsonValue] = {
            "command": row.attempt.command, "context": row.attempt.context,
            "prose": dict[str, JsonValue](prose.items()),
            "grounding_quotes": row.label_subject["grounding_quotes"],
        }
        try:
            verdict = review(
                transport, "writing_assessment", WRITING, subject, WritingReview,
                out / "reviews" / f"{row.ordinal:03}" / "writing",
            )
            reviews[row.ordinal] = verdict
            verdict.verify(prose)
        except REVIEW_ERRORS as error:
            failures[row.ordinal] = type(error).__name__
    return reviews, failures


def _archived_reviews(path: Path, arm: str) -> dict[int, SupportReview]:
    values = [item for item in _OBJECTS.validate_json(path.read_bytes()) if item.get("arm") == arm]
    results = {int(str(item["ordinal"])): SupportReview.model_validate({
        field: item[field] for field in SupportReview.model_fields
    }) for item in values}
    if len(results) != len(values):
        raise IntegrityError("Duplicate archived support reviews")
    return results


def _trace_paths(row: Row, out: Path, archived_pass: Path | None) -> dict[str, JsonValue]:
    paths = {
        "attempt": row.directory / "response.json", "transcript": row.directory / "transcript.json",
        "grounding": row.directory / "grounding.json", "facts": row.directory / "claims.json",
        "jury": row.directory / "jury.json", "citation_support": row.directory / "verified.json",
        "decision": row.directory / "decision.json",
        "handoff": row.directory / "handoff.json",
        "budget": row.batch / "budget", "initial_proposal": row.batch / "initial-attempt.json",
    }
    result: dict[str, JsonValue] = {key: os.path.relpath(path, out) for key, path in paths.items() if path.exists()}
    for key in ("request", "raw_response"):
        result[key + "_turns"] = [os.path.relpath(path, out) for path in sorted(row.batch.glob(f"turn-*/{key}.json"))]
    for kind in ("support", "applicability", "writing"):
        root = archived_pass if archived_pass is not None and kind != "writing" else out
        receipt = root / "reviews" / f"{row.ordinal:03}" / kind / "receipt.json"
        if receipt.parent.is_dir():
            result[kind + "_review"] = os.path.relpath(receipt if receipt.is_file() else receipt.parent, out)
    return result


def score(
    profile: FrozenProfile, rows: list[Row], support: dict[int, SupportReview],
    applicability: dict[int, PassageReview], archive: Path, out: Path, review_failures: dict[int, dict[str, str]],
    *, archived_pass: Path | None = None, writing: dict[int, WritingReview] | None = None,
    writing_failures: dict[int, str] | None = None,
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
    diagnostics: Counter[str] = Counter()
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
                     for key in AXES if expected_values[key] is not None}
            exact = all(axes.values())
            verdict = support.get(row.ordinal)
            passage_review = applicability.get(row.ordinal)
            fully_supported = verdict is not None and verdict.verdict == "fully_supported"
            readable = verdict is not None and verdict.readability == "readable"
            prose = (writing or {}).get(row.ordinal)
            prose_failure = (writing_failures or {}).get(row.ordinal)
            diagnostics.update({
                "jointly_correct_axes_and_route": int(exact and route == expected_route),
                "fact_conflicts": int(row.facts.conflict),
            })
            recovery: dict[str, int] = {}
            if row.searched_saved_docs:
                used = sum(bool(set(pin.passages) & row.saved_passage_ids) for pin in row.facts.pins)
                recovery = {"saved_doc_searches": 1, "saved_passages": len(row.saved_passage_ids),
                            "pins_using_saved_passages": used, "rows_with_saved_passage_pins": int(used > 0)}
                diagnostics.update(recovery)
            writing_readability = prose.readability.verdict if prose else "unmeasured"
            if writing is None and verdict:
                writing_readability = verdict.readability
            writing_support = prose.factual_support.verdict if prose and prose_failure is None else "unmeasured"
            diagnostics.update((f"writing_readability_{writing_readability}", f"writing_support_{writing_support}"))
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
                "rows_with_verified_facts": int(bool(row.facts.pins)),
                "verified_facts": len(row.facts.pins),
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
            handoff_diagnostics: dict[str, JsonValue] = {}
            if row.handoff is not None:
                commit = row.handoff.commit
                fields = commit.proposal.label_fields()
                commit_axes = {key: fields[key] == expected_values[key] for key in axes}
                route_correct = commit.proposed_route == expected_route
                if label is not None and commit.proposed_route != route:
                    raise IntegrityError("Final label routes differently from its policy commit")
                rendered = row.handoff.rendered
                disposition = "writer_failure" if rendered is None else "objected" if label is None else "elaborated"
                diagnostics.update({
                    "decision_commits": 1,
                    "decision_commits_exact_axes": int(all(commit_axes.values())),
                    "decision_commits_correct_route": int(route_correct),
                    f"decision_commits_{disposition}": 1,
                    f"decision_commits_{disposition}_reference_aligned": int(all(commit_axes.values()) and route_correct),
                })
                handoff_diagnostics = {
                    "commit_sha256": commit.sha256, "axes": commit_axes, "proposed_route": commit.proposed_route,
                    "disposition": disposition, "objection_field": rendered.answer.objection.field
                    if rendered is not None and rendered.answer.objection is not None else None,
                }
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
                "citations_verified": row.citations, "verified_facts": len(row.facts.pins),
                "collected_facts_sha256": row.facts.digest, "fact_conflict": row.facts.conflict,
                "writing": {
                    "readability": prose.readability.model_dump(mode="json"),
                    "factual_support": prose.factual_support.model_dump(mode="json") if prose_failure is None else None,
                } if prose else None,
                "writing_review_failure": prose_failure,
                "charged_tokens": row.charge, "generation_calls": row.generation_calls,
                "jury_disposition": row.jury_disposition, "traces": _trace_paths(row, out, archived_pass),
                **({"handoff": handoff_diagnostics} if handoff_diagnostics else {}),
                **({"saved_doc_recovery": recovery} if recovery else {}),
            }, ensure_ascii=False) + "\n")
    (out / "rows.jsonl.partial").rename(out / "rows.jsonl")
    target = (4 * len(rows) + 4) // 5
    summary = _read(archive / "summary.json")
    review_budgets = [RowBudget(path) for path in ((archived_pass or out) / "reviews").glob("*/*")
                      if path.is_dir() and path.name in {"support", "applicability"}]
    writing_budgets = [RowBudget(path) for path in (out / "reviews").glob("*/writing") if path.is_dir()]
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
        "diagnostics": {
            "rows": len(rows), **dict(diagnostics),
            "writing_review_failures": len(writing_failures or {}),
            "writing_calls": sum(budget.calls for budget in writing_budgets),
            "writing_charged_tokens": sum(budget.spent for budget in writing_budgets),
            "writing_readability_source": "prose_only" if writing is not None else "joint_support_review",
            "fact_sufficiency": "unmeasured", "controlled_judgment": "unmeasured",
        },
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
                for name in (
                    "response.json", "transcript.json", "grounding.json", "claims.json", "jury.json", "decision.json",
                    "handoff.json",
                )
                if (folder / name).is_file()
            }
            _ = stream.write(json.dumps({
                "ordinal": ordinal, "candidate_id": candidate.candidate_id,
                "quality": None, "incomplete_at": stage, "traces": traces,
            }) + "\n")


def _fact_diagnostics(
    profile: FrozenProfile, rows: list[Row], archive: Path, out: Path, rubric_path: Path, rubric_digest: str,
    effective: AnnotationConfig, judgment_runtime: LabelingRuntime | None, repeats: int,
) -> dict[str, JsonValue]:
    rubric = FactRubric.load(rubric_path, rubric_digest, profile.pins, archive, [row.candidate.candidate_id for row in rows])
    rules = read_registered_spec((profile.path / "spec.json").read_bytes()).rules
    batch = effective.batch
    assert batch is not None
    # Validate the whole sealed rubric and exact passages before any inference.
    packets = [
        (row, entry, entry.verify(row.candidate, row.facts, rules, batch.grounding))
        for row in rows for entry in (rubric[row.candidate.candidate_id],)
    ]
    sufficiency: Counter[str] = Counter()
    gap_locations: Counter[str] = Counter()
    pin_support: Counter[str] = Counter()
    with (out / "fact-coverage.jsonl").open("x", encoding="utf-8") as stream:
        for row, entry, _ in packets:
            sufficiency[entry.collected_sufficiency] += 1
            pin_support.update(entry.pin_support.values())
            locations = ["in_extracted_passages" if gap.passages else "not_identified_in_extracted_passages"
                         for gap in entry.missing_facts]
            gap_locations.update(locations)
            _ = stream.write(json.dumps({
                "ordinal": row.ordinal, "candidate_id": row.candidate.candidate_id,
                "collected_sufficiency": entry.collected_sufficiency, "pin_support": entry.pin_support,
                "missing_fact_locations": locations, "independently_decidable": entry.expected is not None,
            }, ensure_ascii=False) + "\n")
    result: dict[str, JsonValue] = {
        "rubric_sha256": rubric_digest, "fact_sufficiency": dict(sufficiency), "pin_support": dict(pin_support),
        "missing_fact_locations": dict(gap_locations),
    }
    if judgment_runtime is None:
        return result
    model = batch.labeler_model
    if model is None or batch.jury is None or not batch.jury.bounded_inference:
        raise IntegrityError("Controlled judgment requires a strict bounded producer")
    transport = StrictHTTP(model, judgment_runtime.credential(model.api_key_env) if model.api_key_env else None)
    if any(entry.expected is not None for _, entry, _ in packets):
        transport.check_credential()
    outcomes: list[list[JsonValue]] = []
    with (out / "paired-judgment.jsonl").open("x", encoding="utf-8") as stream:
        for row, entry, passages in packets:
            results = paired_judgments(
                row.candidate, row.attempt.row_input_fingerprint, row.facts, entry, passages, rules, batch.grounding,
                transport, out / "judgment" / f"{row.ordinal:03}", repeats,
            )
            outcomes.append(results)
            _ = stream.write(json.dumps({
                "ordinal": row.ordinal, "candidate_id": row.candidate.candidate_id, "judgments": results,
            }, ensure_ascii=False) + "\n")
    result["controlled_judgment"] = summarize_judgments(outcomes, repeats)
    return result


def _export_fact_review(profile: FrozenProfile, rows: list[Row], archive: Path, out: Path) -> None:
    rules = read_registered_spec((profile.path / "spec.json").read_bytes()).rules
    policy = LabelingRules.from_rules(rules).model_dump(mode="json", exclude={"examples", "scoring_tree"})
    _write(out / "fact-review.json", {
        "profile_pins": dict(profile.pins),
        "archive_input_sha256": sha256((archive / "run-input.json").read_bytes()).hexdigest(),
        "policy": policy,
        "rows": [{
            "ordinal": row.ordinal,
            "candidate": row.candidate.model_dump(mode="json", include={"candidate_id", "command", "util", "context"}),
            "collected_sha256": row.facts.digest,
            "pins": [pin.model_dump(mode="json") for pin in row.facts.pins],
            "passages": row.passages,
            "fact_conflict": row.facts.conflict,
        } for row in rows],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--profile", default="frozen-development", help="Private profile path or installed profile name")
    _ = parser.add_argument("--sources", choices=("allowlisted", "unrestricted"), default="allowlisted")
    _ = parser.add_argument("--workflow", choices=("jury", "single-agent"), default="jury")
    _ = parser.add_argument(
        "--direct-finalization", action="store_true",
        help="Use one finalization call (the default for a fresh single-agent pass)",
    )
    _ = parser.add_argument(
        "--saved-doc-recovery", action="store_true", help="Search saved pages for missing facts in a fresh single-agent pass",
    )
    _ = parser.add_argument("--out", type=Path, help="Fresh private output path (default: a new temporary directory)")
    _ = parser.add_argument("--archive", type=Path, help="Rescore an existing evaluator directory without inference")
    _ = parser.add_argument("--support-reviews", type=Path, help="Archived blind reviews, required with --archive")
    _ = parser.add_argument("--support-arm", default="C", help="Name used in the archived support ledger")
    _ = parser.add_argument("--archive-pass", type=Path, help="Verify and rescore a native pass and its blind receipts")
    _ = parser.add_argument("--audit-writing", action="store_true", help="Request a blind, prose-only review of each label")
    _ = parser.add_argument("--export-fact-review", action="store_true", help="Export private evidence for factual review")
    _ = parser.add_argument("--fact-rubric", type=Path, help="Score fact coverage against sealed independent adjudication")
    _ = parser.add_argument("--fact-rubric-sha256", help="SHA-256 of the sealed independent fact rubric")
    _ = parser.add_argument("--compare-judgments", action="store_true", help="Run both no-retrieval judgment arms")
    _ = parser.add_argument("--judgment-repeats", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.support_reviews):
        parser.error("--archive and --support-reviews must be provided together")
    if args.archive_pass and args.archive:
        parser.error("--archive-pass cannot be combined with --archive")
    if args.direct_finalization and (args.workflow != "single-agent" or args.archive or args.archive_pass):
        parser.error("--direct-finalization requires a fresh --workflow single-agent pass")
    if args.saved_doc_recovery and (args.workflow != "single-agent" or args.archive or args.archive_pass):
        parser.error("--saved-doc-recovery requires a fresh --workflow single-agent pass")
    if bool(args.fact_rubric) != bool(args.fact_rubric_sha256):
        parser.error("--fact-rubric and --fact-rubric-sha256 must be provided together")
    if args.fact_rubric and not args.archive_pass:
        parser.error("--fact-rubric requires --archive-pass so that evidence is frozen before adjudication")
    if args.compare_judgments and not args.fact_rubric:
        parser.error("--compare-judgments requires --fact-rubric")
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
    archived_pass: Path | None = args.archive_pass
    archive: Path = (archived_pass / "evaluation") if archived_pass else args.archive or (out / "evaluation")
    replay = bool(args.archive or archived_pass)
    stage = "evaluation"
    runtime = None
    try:
        if not replay or args.audit_writing or args.compare_judgments:
            home = os.environ.get("CODEBENCH_HOME")
            if not home:
                raise ValueError("CODEBENCH_HOME must point to the labeling dataset home")
            runtime = LabelingRuntime.for_home(Path(home))
        if not replay:
            assert runtime is not None
            _ = run_evaluation(profile.path / "cohort.json", profile.path / "annotation.json", archive,
                                 "development", runtime=runtime, unrestricted_public=args.sources == "unrestricted",
                                 single_agent=args.workflow == "single-agent",
                                 saved_doc_recovery=args.saved_doc_recovery)
        stage = "verification"
        rows = read_rows(profile, archive)
        if args.export_fact_review:
            _export_fact_review(profile, rows, archive, out)
        stage = "blind_review"
        if args.archive:
            support, applicability, review_failures = _archived_reviews(args.support_reviews, args.support_arm), {}, {}
        else:
            support, applicability, review_failures = _blind_review(profile, rows, out, runtime, archived=archived_pass)
        writing, writing_failures = None, {}
        if args.audit_writing:
            stage = "writing_review"
            assert runtime is not None and profile.annotation.batch is not None and profile.annotation.batch.jury is not None
            model = profile.annotation.batch.jury.model
            writing, writing_failures = _writing_reviews(rows, out, StrictHTTP(
                model, runtime.credential(model.api_key_env) if model.api_key_env else None,
            ))
        stage = "scoring"
        metrics = score(
            profile, rows, support, applicability, archive, out, review_failures,
            archived_pass=archived_pass, writing=writing, writing_failures=writing_failures,
        )
        effective = AnnotationConfig.model_validate_json(json.dumps(_read(archive / "run-input.json")["annotation"]))
        metrics["sources"] = (
            "archived" if args.archive else
            "unrestricted" if effective.batch and effective.batch.grounding.unrestricted_public else "allowlisted"
        )
        metrics["workflow"] = "single-agent" if effective.batch is not None and effective.batch.single_agent else "jury"
        if effective.batch is not None and effective.batch.single_agent:
            metrics["finalization"] = effective.batch.single_agent_finalization or "legacy"
            if effective.batch.saved_doc_recovery:
                metrics["saved_doc_recovery"] = True
        if archived_pass is not None:
            metrics["evaluated_revision"] = _read(archived_pass / "metrics.json")["runner_revision"]
        if args.fact_rubric:
            stage = "controlled_judgment" if args.compare_judgments else "fact_diagnostics"
            diagnostics = OBJECT.validate_python(metrics["diagnostics"])
            metrics["diagnostics"] = diagnostics | _fact_diagnostics(
                profile, rows, archive, out, args.fact_rubric, args.fact_rubric_sha256, effective,
                runtime if args.compare_judgments else None, args.judgment_repeats,
            )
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
    diagnostics = OBJECT.validate_python(metrics["diagnostics"])
    print(f"Facts: {metrics['rows_with_verified_facts']}/{metrics['rows']} with verified pins; "
          f"sufficiency: {diagnostics['fact_sufficiency']}")
    print(f"Judgment (live, axes and route): {diagnostics['jointly_correct_axes_and_route']}/{metrics['rows']}  "
          f"Writing readable: {diagnostics.get('writing_readability_readable', 0)}/{metrics['rows']}")
    if args.fact_rubric:
        print(f"Fact coverage: {out / 'fact-coverage.jsonl'}")
    if args.compare_judgments:
        print(f"Paired judgments: {out / 'paired-judgment.jsonl'}")
    print(f"Metrics: {out / 'metrics.json'}\nTraces:  {out / 'rows.jsonl'}")
    if metrics["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
