from typing import Protocol

from pydantic import JsonValue

from codebench_pipeline.dataset_records import OTHER_RISK_ID


class ReviewableDecision(Protocol):
    @property
    def risk_id(self) -> str: ...
    @property
    def decision(self) -> str: ...
    @property
    def category_confidence(self) -> str: ...
    @property
    def risk_confidence(self) -> str: ...
    @property
    def severity_confidence(self) -> str: ...
    @property
    def class_confidence(self) -> str: ...


def requires_human_review(label: ReviewableDecision) -> bool:
    if label.risk_id == OTHER_RISK_ID:
        return False
    return label.decision == "needs_review" or any(
        confidence != "high"
        for confidence in (
            label.category_confidence,
            label.risk_confidence,
            label.severity_confidence,
            label.class_confidence,
        )
    )


def category_exclusion_reasons(
    category: JsonValue, expected_category: str, risk: JsonValue, decision: JsonValue, confidence: JsonValue,
) -> list[str]:
    reasons: list[str] = []
    if category != expected_category:
        reasons.append("different_category")
    if risk == OTHER_RISK_ID:
        reasons.append("no_configured_risk")
    elif decision == "reject":
        reasons.append("label_rejected")
    if confidence not in ("medium", "high"):
        reasons.append("low_category_confidence")
    return reasons


def proposed_label_route(label: ReviewableDecision, category: str, expected_category: str) -> str:
    if category_exclusion_reasons(category, expected_category, label.risk_id, label.decision, label.category_confidence):
        return "category_excluded"
    if requires_human_review(label):
        return "eligible_review_required_before_dedup"
    return "eligible_no_review_before_dedup"
