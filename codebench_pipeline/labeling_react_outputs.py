"""Export native evaluation projections for an independent downstream scorer."""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling_protocol import LiveSupport
from codebench_pipeline.category_eligibility import category_eligible_annotations
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.dataframe_schemas import LabelingAttemptsTable, frame_records, validated_frame
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.labeling_eval import EvaluationCohort
from codebench_pipeline.labeling_jury import verify_jury_receipt
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.labeling_outcomes import LabelingAttempt, validate_attempts
from codebench_pipeline.labeling_stage_settings import LabelingRules, ProposalRules
from codebench_pipeline.labeling_tables import proposed_from_attempts
from codebench_pipeline.review_policy import requires_human_review
from codebench_pipeline.storage import IntegrityError

_ATTEMPTS = TypeAdapter(list[LabelingAttempt])


class _NativeReceipt(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    candidate_id: str
    conversation_id: str
    row_input_fingerprint: str
    status: str
    producer_evidence_sha256: str | None = None


def _first_attempt(root: Path, final: LabelingAttempt) -> LabelingAttempt:
    reference = Path("label") / hashlib.sha256(final.candidate_id.encode()).hexdigest() / "receipt.json"
    if final.attempt_evidence_reference != reference.as_posix():
        raise IntegrityError("Native outcome references an unexpected row receipt")
    target = root / "inference" / reference
    receipt = _NativeReceipt.model_validate_json(target.read_bytes())
    if (
        receipt.candidate_id != final.candidate_id
        or receipt.row_input_fingerprint != final.row_input_fingerprint
        or receipt.status != final.status
        or Path(receipt.conversation_id).name != receipt.conversation_id
        or receipt.conversation_id in {"", ".", ".."}
    ):
        raise IntegrityError("Native Qwen terminal receipt does not match the outcome")
    initial = root / "inference" / "batches" / receipt.conversation_id / "initial-attempt.json"
    jury_path = target.with_name("jury.json")
    if not initial.exists() and not jury_path.exists():
        if (
            final.status != "failure"
            or final.failure_code.startswith("jury_")
            or receipt.producer_evidence_sha256
        ):
            raise IntegrityError("Missing first-attempt capture for a row that reached jury")
        return final
    if not initial.is_file() or not jury_path.is_file():
        raise IntegrityError("Incomplete first-attempt capture or jury receipt")
    first = LabelingAttempt.model_validate_json(initial.read_bytes())
    jury = JuryReceipt.model_validate_json(jury_path.read_bytes())
    support = LiveSupport.model_validate_json(target.with_name("verified.json").read_bytes())
    if (
        (first.candidate_id, first.row_input_fingerprint, first.attempt_evidence_reference)
        != (final.candidate_id, final.row_input_fingerprint, final.attempt_evidence_reference)
        or first.status != "success"
        or first.label != jury.rounds[0].proposal.label
        or jury.max_reconciliation_rounds != 2
        or jury.producer_evidence_sha256 != receipt.producer_evidence_sha256
    ):
        raise IntegrityError("Initial Qwen attempt is not bound to the first judged proposal and row")
    verify_jury_receipt(jury, final, support)
    return first


def _write(root: Path, name: str, payload: JsonValue) -> str:
    body = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with (root / name).open("xb") as stream:
        _ = stream.write(body)
    return hashlib.sha256(body).hexdigest()


def eligible_attempt_ids(attempts: list[LabelingAttempt], rules: CategoryRules) -> set[str]:
    frame = validated_frame([attempt.model_dump(mode="json") for attempt in attempts], LabelingAttemptsTable)
    proposals = proposed_from_attempts(frame, ProposalRules.from_rules(rules))
    return {
        str(row["candidate_id"])
        for row in frame_records(category_eligible_annotations(proposals, rules.category_id))
    }


def project_attempt_route(attempt: LabelingAttempt, routes: tuple[set[str], set[str]]) -> dict[str, JsonValue]:
    eligible, holds = routes
    label = attempt.label
    disposition, decision = "label_failure", None
    if label is not None:
        decision = label.decision
        disposition = "category_excluded"
        if attempt.candidate_id in eligible:
            disposition = (
                "eligible_review_required_before_dedup"
                if requires_human_review(label) or attempt.candidate_id in holds
                else "eligible_no_review_before_dedup"
            )
    return {
        "candidate_id": attempt.candidate_id,
        "native_status": attempt.status,
        "failure_code": attempt.failure_code,
        "decision": decision,
        "disposition": disposition,
        "documentation_manifest_digest": attempt.documentation_manifest_digest,
        "original_human_review_hold": attempt.candidate_id in holds,
    }


def _read_arm(root: Path, candidates: list[CandidateRecord], rules: CategoryRules) -> list[LabelingAttempt]:
    attempts = _ATTEMPTS.validate_json((root / "attempts.json").read_bytes())
    validate_attempts(candidates, attempts, LabelingRules.from_rules(rules))
    if [row.candidate_id for row in attempts] != [row.candidate_id for row in candidates]:
        raise IntegrityError("Native outcome order does not match the pinned cohort")
    return attempts


def export_arms(root: Path, cohort: EvaluationCohort, rules: CategoryRules) -> None:
    """Seal all three attempt streams and scorer-compatible native dispositions."""
    candidates = [record.candidate() for record in cohort.records]
    qwen = root / "J"
    jury = _read_arm(qwen, candidates, rules)
    luna = _read_arm(root / "S", candidates, rules)
    first = [_first_attempt(qwen, attempt) for attempt in jury]
    validate_attempts(candidates, first, LabelingRules.from_rules(rules))
    first_eligible = eligible_attempt_ids(first, rules)
    holds = {
        row.candidate_id
        for row in first
        if row.candidate_id in first_eligible and row.label is not None and requires_human_review(row.label)
    }
    control = root / "Q"
    control.mkdir(mode=0o700)
    _ = _write(control, "attempts.json", [row.model_dump(mode="json") for row in first])
    digests: dict[str, JsonValue] = {}
    for arm, attempts, eligible, protected in (
        ("Q", first, first_eligible, set[str]()),
        ("S", luna, eligible_attempt_ids(luna, rules), set[str]()),
        ("J", jury, eligible_attempt_ids(jury, rules), holds),
    ):
        path = root / arm
        digest = _write(path, "per-id.json", [project_attempt_route(row, (eligible, protected)) for row in attempts])
        digests[arm] = {
            "attempts_sha256": hashlib.sha256((path / "attempts.json").read_bytes()).hexdigest(),
            "per_id_sha256": digest,
        }
    _ = _write(
        root,
        "sealed.json",
        {
            "contract": "native-react-qwen-luna-v1",
            "rows": len(first),
            "source_cohort_sha256": hashlib.sha256(
                (root / "inputs" / "cohort.json").read_bytes()
            ).hexdigest(),
            "registered_spec_sha256": hashlib.sha256(
                (root / "inputs" / "spec.json").read_bytes()
            ).hexdigest(),
            "Q_source": "J:pre-jury-initial-attempt",
            "arms": digests,
        },
    )
