"""Row-local claim review. Only an independently reviewed, source-bound draft can become a pin."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from codebench_pipeline.storage import IntegrityError, fingerprint

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ClaimKey = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
ClaimText = Annotated[str, Field(min_length=1, max_length=800)]
FACT_CONTRACT = "incremental-facts-v2"
type ClaimField = Literal["syntax", "description", "membership", "class", "severity", "fact"]
type Finding = Literal["pin", "narrow", "missing"]
_OBJECT = TypeAdapter(dict[str, JsonValue])


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ClaimDraft(_Record):
    key: ClaimKey
    field: ClaimField
    statement: ClaimText
    applies_when: ClaimText
    passages: tuple[Digest, ...] = Field(max_length=16)
    premises: tuple[ClaimKey, ...] = Field(max_length=16)


class FactBasis(_Record):
    justification: ClaimText
    facts: tuple[ClaimKey, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def verify_basis(self) -> Self:
        if not self.justification.strip() or len(set(self.facts)) != len(self.facts):
            raise ValueError("Provide a written justification and distinct fact keys")
        return self


class DecisionReasons(_Record):
    membership: FactBasis
    execution_class: FactBasis
    severity: FactBasis

    def references(self, state: "RowClaims") -> set[str]:
        pins = {pin.claim.key: pin.claim.passages for pin in state.pins if pin.claim.field == "fact"}
        cited = set((*self.membership.facts, *self.execution_class.facts, *self.severity.facts))
        if not cited <= pins.keys():
            raise IntegrityError("Every decision must reference verified facts from this command pass")
        return {ref for key in cited for ref in pins[key]}


class FactQuestion(_Record):
    question: ClaimText


class DelegatedFactQuestion(FactQuestion):
    working_note: ClaimText = Field(description="A short provisional interpretation to revisit after grounding.")


class FactAnswer(_Record):
    facts: tuple[ClaimKey, ...] = Field(max_length=16)
    gap: str = Field(max_length=800)

    @classmethod
    def bounded_schema(cls, keys: list[JsonValue], *, targeted: bool) -> dict[str, JsonValue]:
        fields = _OBJECT.validate_python(cls.model_json_schema()["properties"])
        facts = _OBJECT.validate_python(fields["facts"])
        gap = _OBJECT.validate_python(fields["gap"])
        missing: dict[str, JsonValue] = {
            "type": "object", "properties": {"facts": {**facts, "maxItems": 0}, "gap": {**gap, "minLength": 1}},
        }
        if not keys:
            return missing
        answered: dict[str, JsonValue] = {
            "type": "object", "properties": {
                "facts": {**facts, "minItems": 1, "items": {"enum": keys}},
                "gap": {"const": ""} if targeted else gap,
            },
        }
        return {"anyOf": [answered, missing]}

    def verify(self, state: "RowClaims", *, targeted: bool) -> None:
        keys = {p.claim.key for p in state.pins if p.claim.field == "fact"}
        if len(set(self.facts)) != len(self.facts) or not set(self.facts) <= keys:
            raise IntegrityError("Report only distinct keys of verified facts from this pass")
        if not self.facts and not self.gap.strip():
            raise IntegrityError("Report the missing fact when no pins answer the crawl")
        if targeted and self.facts and self.gap.strip():
            raise IntegrityError("Answer the question with verified facts or report a gap")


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
            if not draft.passages and (draft.field == "fact" or not draft.premises):
                assessment["properties"]["finding"] = {"type": "string", "enum": ["missing", "narrow"]}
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

    def edit_schema(self, *, facts_only: bool = False) -> dict[str, JsonValue]:
        schema = DraftChange.model_json_schema()
        schema["properties"]["revision"] = {"type": "string", "enum": [self.revision]}
        draft = schema["$defs"]["ClaimDraft"]["properties"]
        if facts_only:
            draft["field"] = {"type": "string", "enum": ["fact"]}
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

    def bounded_edit_schema(self) -> dict[str, JsonValue]:
        existing = {draft.key for draft in self.drafts}
        occupied = existing | {pin.claim.key for pin in self.pins}
        keys = sorted(existing) if existing else [
            f"fact_{index}" for index in range(1, len(occupied) + 3) if f"fact_{index}" not in occupied
        ][:2]
        definitions = _OBJECT.validate_python(self.edit_schema(facts_only=True)["$defs"])
        draft = _OBJECT.validate_python(definitions["ClaimDraft"])
        fields = _OBJECT.validate_python(draft["properties"])
        del fields["key"], fields["field"]
        alternatives: list[JsonValue] = [
            {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
            {"type": "null"},
        ]
        if existing:
            alternatives.append({"const": "withdraw"})
        return _OBJECT.validate_python({
            "type": "object",
            "properties": {key: {"anyOf": alternatives} for key in keys},
            "required": keys,
            "additionalProperties": False,
        })

    def bounded_edit(self, arguments: dict[str, JsonValue]) -> DraftChange:
        return DraftChange(
            revision=self.revision,
            upsert=tuple(
                ClaimDraft.model_validate_json(
                    _OBJECT.dump_json({**value, "key": key, "field": "fact"})
                )
                for key, value in arguments.items() if isinstance(value, dict)
            ),
            withdraw=tuple(key for key, value in arguments.items() if value == "withdraw"),
        )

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

    def require_fact_basis(self, reasons: DecisionReasons, references: set[str]) -> None:
        if self.conflict:
            raise IntegrityError("Cannot compose decisions after a pinned evidence conflict")
        if references != reasons.references(self):
            raise IntegrityError("Final citations must match the passages behind the cited facts")


class ClaimWave(_Record):
    passages: tuple[Digest, ...]
    edit: DraftChange
    review: ClaimReview

class ClaimHistory(_Record):
    contract: Literal["incremental-claims-v1", "incremental-facts-v2"] = "incremental-claims-v1"
    candidate_id: str
    row_input_fingerprint: Digest
    waves: tuple[ClaimWave, ...] = ()

    def replay(self) -> RowClaims:
        state = RowClaims(candidate_id=self.candidate_id, row_input_fingerprint=self.row_input_fingerprint)
        for wave in self.waves:
            edited = self.edit(state.offer(wave.passages), wave.edit)
            state = self.review(edited, wave.review, set(state.offered))
        return state

    def edit(self, state: RowClaims, change: DraftChange) -> RowClaims:
        if self.contract == FACT_CONTRACT and any(
            claim.field != "fact" for claim in change.upsert
        ):
            raise IntegrityError("Only command facts can be drafted or pinned")
        return state.edit(change)

    def review(self, state: RowClaims, verdict: ClaimReview, previously_offered: set[str]) -> RowClaims:
        if self.contract == FACT_CONTRACT:
            pinned = {finding.key for finding in verdict.findings if finding.finding == "pin"}
            if any(not draft.passages for draft in state.drafts if draft.key in pinned):
                raise IntegrityError("A fact pin needs a direct publisher passage")
            if verdict.conflict and not set(verdict.conflict.opposing_passages) - previously_offered:
                raise IntegrityError("A new conflict must cite an opposing passage from this review")
        return state.review(verdict)
