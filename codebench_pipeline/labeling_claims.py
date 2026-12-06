"""Row-local claim review. Only an independently reviewed, source-bound draft can become a pin."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from codebench_pipeline.storage import IntegrityError, fingerprint

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ClaimKey = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
ClaimText = Annotated[str, Field(min_length=1, max_length=800)]
type ClaimField = Literal["syntax", "description", "membership", "class", "severity"]
type Finding = Literal["pin", "narrow", "missing"]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ClaimDraft(_Record):
    key: ClaimKey
    field: ClaimField
    statement: ClaimText
    applies_when: ClaimText
    passages: tuple[Digest, ...] = Field(max_length=16)
    premises: tuple[ClaimKey, ...] = Field(max_length=16)


class DraftChange(_Record):
    revision: Digest
    # Omitted drafts and all pins survive. Only unpinned drafts may be withdrawn.
    upsert: tuple[ClaimDraft, ...] = Field(max_length=32)
    withdraw: tuple[ClaimKey, ...] = Field(max_length=32)


class ClaimFinding(_Record):
    key: ClaimKey
    finding: Finding
    explanation: ClaimText


class _Assessment(_Record):
    finding: Finding
    explanation: ClaimText


class PinConflict(_Record):
    pinned_key: ClaimKey
    opposing_passages: tuple[Digest, ...] = Field(min_length=1, max_length=16)
    incompatible_fact: ClaimText
    same_conditions_because: ClaimText


class ReviewAnswers(_Record):
    revision: Digest
    findings: dict[ClaimKey, _Assessment] | None
    conflict: PinConflict | None

    def verdict(self) -> "ClaimReview":
        if self.findings is None and self.conflict is None:
            raise ValueError("A claim review needs findings or a conflict")
        return ClaimReview(
            revision=self.revision,
            conflict=self.conflict,
            findings=tuple(
                ClaimFinding(key=key, **a.model_dump()) for key, a in (self.findings or {}).items()
            ),
        )


class ClaimReview(_Record):
    revision: Digest
    findings: tuple[ClaimFinding, ...] = Field(max_length=32)
    conflict: PinConflict | None


class ReviewedPin(_Record):
    claim: ClaimDraft
    judgment: ClaimFinding
    reviewed_revision: Digest


class RowClaims(_Record):
    candidate_id: str
    row_input_fingerprint: Digest
    parent: Digest | None = None
    pins: tuple[ReviewedPin, ...] = ()
    drafts: tuple[ClaimDraft, ...] = ()
    findings: tuple[ClaimFinding, ...] = ()
    # A passage ID is bound to the exact fetch and offsets; see LiveSupport.
    offered: tuple[Digest, ...] = ()
    conflict: PinConflict | None = None

    @property
    def revision(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    def message(self) -> dict[str, JsonValue]:
        return {"revision": self.revision, "evidence_state": self.model_dump(mode="json")}

    def review_schema(self) -> dict[str, JsonValue]:
        schema = ReviewAnswers.model_json_schema()
        properties: dict[str, JsonValue] = {}
        for draft in self.drafts:
            assessment = _Assessment.model_json_schema()
            if not (draft.passages or draft.premises):
                assessment["properties"]["finding"]["enum"] = ["missing", "narrow"]
            properties[draft.key] = assessment
        # Null is allowed only alongside a concrete conflict, which ends all further review.
        findings: dict[str, JsonValue] = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
            "required": list[JsonValue](properties),
        }
        schema["properties"]["findings"] = {"anyOf": [findings, {"type": "null"}]} if self.pins else findings
        if not self.pins:
            schema["properties"]["conflict"] = {"type": "null"}
        return TypeAdapter(dict[str, JsonValue]).validate_python(schema)

    def edit_schema(self) -> dict[str, JsonValue]:
        schema = DraftChange.model_json_schema()
        schema["properties"]["revision"] = {"type": "string", "enum": [self.revision]}
        draft = schema["$defs"]["ClaimDraft"]["properties"]
        pins = [pin.claim.key for pin in self.pins]
        for field, offered in (("premises", pins), ("passages", list(self.offered))):
            if offered:
                draft[field]["items"] = {"type": "string", "enum": offered}
            else:
                draft[field]["maxItems"] = 0
        draft["premises"]["description"] = (
            "Previously pinned claim keys only. Use [] in the first wave or when citing a passage directly."
        )
        return TypeAdapter(dict[str, JsonValue]).validate_python(schema)

    @model_validator(mode="after")
    def verify_state(self) -> Self:
        keys = [p.claim.key for p in self.pins] + [c.key for c in self.drafts]
        if len(set(keys)) != len(keys) or len(set(self.offered)) != len(self.offered):
            raise ValueError("Duplicate claim or passage identity")
        known: set[str] = set()
        for pin in self.pins:
            if (
                pin.judgment.key != pin.claim.key
                or pin.judgment.finding != "pin"
                or not pin.claim.passages
                and not pin.claim.premises
                or not set(pin.claim.premises) <= known
            ):
                raise ValueError("Pin lacks an applicable independent finding or an earlier pinned basis")
            known.add(pin.claim.key)
        if any(
            not set(c.passages) <= set(self.offered) or not set(c.premises) <= known
            for c in (*[p.claim for p in self.pins], *self.drafts)
        ):
            raise ValueError("Claim cites unoffered evidence or an unpinned premise")
        return self

    def _require_current(self, revision: str) -> None:
        if self.conflict is not None or self.revision != revision:
            raise IntegrityError("Conflicted or stale row evidence revision")

    def offer(self, passages: tuple[str, ...]) -> Self:
        self._require_current(self.revision)
        offered = tuple(dict.fromkeys((*self.offered, *passages)))
        if offered == self.offered:
            return self
        return self.model_validate(self.model_dump() | {"offered": offered, "parent": self.revision})

    def edit(self, change: DraftChange) -> Self:
        self._require_current(change.revision)
        keys = [c.key for c in change.upsert] + list(change.withdraw)
        drafts = {c.key: c for c in self.drafts}
        if (
            len(set(keys)) != len(keys)
            or set(keys).intersection(p.claim.key for p in self.pins)
            or not set(change.withdraw) <= drafts.keys()
        ):
            raise IntegrityError("Draft change overwrites a pin or addresses an invalid draft")
        for key in change.withdraw:
            del drafts[key]
        drafts.update((c.key, c) for c in change.upsert)
        # A disputed draft's previous finding remains visible until an independent recheck.
        return self.model_validate(
            self.model_dump()
            | {
                "parent": self.revision,
                "drafts": tuple(drafts.values()),
                "findings": tuple(f for f in self.findings if f.key in drafts),
            }
        )

    def review(self, review: ClaimReview) -> Self:
        self._require_current(review.revision)
        if (conflict := review.conflict) is not None:
            pin = next((p for p in self.pins if p.claim.key == conflict.pinned_key), None)
            if pin is None or not set(conflict.opposing_passages) <= set(self.offered):
                raise IntegrityError(
                    "Conflict fails to identify the pin and its candidate-bound counterevidence"
                )
            return self.model_copy(update={"parent": self.revision, "conflict": conflict})
        findings = {f.key: f for f in review.findings}
        if len(findings) != len(review.findings) or findings.keys() != {d.key for d in self.drafts}:
            raise IntegrityError("Judge did not address exactly the outstanding drafts")
        accepted = tuple(
            ReviewedPin(claim=d, judgment=findings[d.key], reviewed_revision=self.revision)
            for d in self.drafts
            if findings[d.key].finding == "pin"
        )
        return self.model_validate(
            self.model_dump()
            | {
                "parent": self.revision,
                "pins": (*self.pins, *accepted),
                "drafts": tuple(d for d in self.drafts if findings[d.key].finding != "pin"),
                "findings": tuple(f for f in review.findings if f.finding != "pin"),
            }
        )

    def require_complete(
        self, references: set[str], *, latest_evidence_reviewed: bool = True, claim_review_open: bool = True
    ) -> None:
        if self.conflict:
            raise IntegrityError("Cannot finalize a row with a pinned evidence conflict.")
        pinned = {pin.claim.field for pin in self.pins}
        missing = [f for f in ("syntax", "description", "membership", "class", "severity") if f not in pinned]
        blockers: list[str] = []
        if not latest_evidence_reviewed:
            blockers.append("Judge has not reviewed the latest evidence.")
        if missing:
            blockers.append(
                f"Missing pin fields: {', '.join(missing)}. Coverage uses the pinned claim's field, not its key."
            )
            if claim_review_open:
                blockers.append("For each missing field, submit a supported draft with that field via edit_claims; "
                                "use a fresh key if the old key is already pinned.")
        if self.drafts:
            blockers.append("Outstanding drafts must also be resolved before submitting a label.")
        if blockers:
            if not claim_review_open:
                blockers.append("No claim reviews remain. Use finalize with label=null, a failure_code and "
                                "failure_detail, no evidence IDs and no supporting quotes.")
            raise IntegrityError(" ".join(blockers))
        if references != {ref for pin in self.pins for ref in pin.claim.passages}:
            raise IntegrityError("Final citations differ from the pinned passages")


class ClaimWave(_Record):
    passages: tuple[Digest, ...]
    edit: DraftChange
    review: ClaimReview

    def apply(self, state: RowClaims) -> RowClaims:
        return state.offer(self.passages).edit(self.edit).review(self.review)


class ClaimHistory(_Record):
    contract: Literal["incremental-claims-v1"] = "incremental-claims-v1"
    candidate_id: str
    row_input_fingerprint: Digest
    waves: tuple[ClaimWave, ...] = ()

    def replay(self) -> RowClaims:
        state = RowClaims(candidate_id=self.candidate_id, row_input_fingerprint=self.row_input_fingerprint)
        for wave in self.waves:
            state = wave.apply(state)
        return state
