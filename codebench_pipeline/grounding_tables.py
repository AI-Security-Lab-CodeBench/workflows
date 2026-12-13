from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling import (
    BatchExecution,
    LabelingGeneration,
    prepare_batch_rows,
    run_prepared_batches,
)
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.batch_labeling_protocol import LiveSupport
from codebench_pipeline.batch_labeling_ranked import (
    QUOTA_DEFERRED,
    QUOTA_RECEIPT,
    RankedLabeling,
)
from codebench_pipeline.command_shortlist import RankedCommand
from codebench_pipeline.dataframe_schemas import (
    FilteredCommandsTable,
    LabelingAttemptsTable,
    RerankedCommandsTable,
    SourceDocumentsTable,
    model_records,
    validated_frame,
)
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.grounding import GuardedEvidence, OperationReceiptBuffer
from codebench_pipeline.grounding_inventory import SharedOperations, documentation_captures
from codebench_pipeline.grounding_sources import CandidateEvidence
from codebench_pipeline.grounding_tools import GroundingConfig, GroundingOrigins
from codebench_pipeline.keenable_receipts import CaptureLock
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_jury import verify_jury_consensus
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.labeling_outcomes import LabelingAttempt, validate_attempts
from codebench_pipeline.labeling_replay import LabelingReplay
from codebench_pipeline.labeling_stage_settings import LabelingSources
from codebench_pipeline.repository_config import SourceWeight
from codebench_pipeline.repository_receipts import RepositoryRun
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError

SUPPORT_ATTR: Final = "labeling_support"
JURY_ATTR: Final = "labeling_jury"
JURY_BINDING_ATTR: Final = "labeling_jury_binding"
_HISTORICAL_SUPPORT_ATTR: Final = "v2_labeling_support"
_SUPPORT: Final = TypeAdapter(dict[str, str])


def labeling_supports(frame: DataFrame[LabelingAttemptsTable]) -> dict[str, str]:
    attr = SUPPORT_ATTR if SUPPORT_ATTR in frame.attrs else _HISTORICAL_SUPPORT_ATTR
    return _SUPPORT.validate_python(frame.attrs.get(attr))


def verify_live_support(
    frame: DataFrame[LabelingAttemptsTable],
    grounding: GroundingOrigins,
    *,
    selected: frozenset[str] | None = None,
) -> None:
    supports = labeling_supports(frame)
    successes = {
        item.candidate_id: item for item in model_records(frame, LabelingAttempt) if item.status == "success"
    }
    if supports.keys() != successes.keys() or (selected is not None and not selected <= successes.keys()):
        raise IntegrityError("Labeling attempts do not have exact success-to-support coverage")
    for identity in successes.keys() if selected is None else selected:
        attempt = successes[identity]
        LiveSupport.model_validate_json(supports[identity]).verify(attempt, attempt, grounding)


def verify_jury_support(
    frame: DataFrame[LabelingAttemptsTable], *, expected_binding: str | None = None,
    require_independent_assessment: bool = False,
) -> None:
    """Verify exact success coverage and bind every final proposal to its consensus."""
    binding = frame.attrs.get(JURY_BINDING_ATTR)
    raw = frame.attrs.get(JURY_ATTR)
    if binding is None and raw is None and expected_binding is None and not require_independent_assessment:
        return
    if not isinstance(binding, str) or (expected_binding is not None and binding != expected_binding):
        raise IntegrityError("Labeling frame lacks the expected jury role binding")
    receipts = _SUPPORT.validate_python(raw)
    supports = labeling_supports(frame)
    successes = {
        item.candidate_id: item for item in model_records(frame, LabelingAttempt) if item.status == "success"
    }
    if receipts.keys() != successes.keys() or not successes.keys() <= supports.keys():
        raise IntegrityError("Labeling frame jury receipts do not cover its successful rows")
    for identity, attempt in successes.items():
        receipt = JuryReceipt.model_validate_json(receipts[identity])
        if receipt.binding != binding:
            raise IntegrityError("Labeling frame contains a mismatched jury role binding")
        if require_independent_assessment and receipt.review_mode != "independent":
            raise IntegrityError("Labeling frame lacks the required independent policy assessment")
        verify_jury_consensus(receipt, attempt, LiveSupport.model_validate_json(supports[identity]))


@dataclass(frozen=True, slots=True)
class LabelingEvidenceInputs:
    """Read historical capture-grounding inputs; not part of live labeling."""

    run: RepositoryRun
    collection: LabelingSources
    grounding: GroundingConfig
    documentation_capture: DataFrame[SourceDocumentsTable]

    def admission(
        self,
        frame: DataFrame[FilteredCommandsTable] | DataFrame[LabelingAttemptsTable],
        *,
        operation_receipts: OperationReceiptBuffer | None = None,
    ) -> GuardedEvidence:
        run = self.run
        sources = CandidateEvidence.from_frame(frame, run, self.collection)
        return GuardedEvidence(
            sources,
            self.grounding,
            run.dataset_home / "label-grounding-v2" / run.dataset_id,
            SharedOperations(
                sources,
                sources.provider.read_bodies(sources.lock)
                if sources.provider is not None and isinstance(sources.lock, CaptureLock)
                else {},
                documentation_captures(
                    sources.repositories["documentation"], self.documentation_capture, run
                ),
            )
            if sources.source_scoped
            else None,
            operation_receipts,
        )


@dataclass(frozen=True, slots=True)
class GuardedLabeling:
    mapped: GuardedLabelingConfig
    batch: BatchLabelingConfig
    execution: BatchExecution
    replay: LabelingReplay | None = field(default=None, kw_only=True)

    def attempts(
        self,
        commands: DataFrame[FilteredCommandsTable] | DataFrame[RerankedCommandsTable],
        evidence: Path,
        generation: LabelingGeneration | None = None,
    ) -> DataFrame[LabelingAttemptsTable]:
        eligible = commands.loc[commands["filter_decision"] == "eligible"]
        policy = self.batch.priority_screen
        if policy is not None and (policy.cluster_sample is not None or policy.subcommand_shortlist is not None):
            if "sample_position" not in eligible:
                raise IntegrityError("Materialize the configured labeling cohort before labeling")
            if policy.subcommand_shortlist is not None:
                receipt = commands.attrs.get("ranking", {}).get("subcommand_shortlist", {})
                if any(receipt.get(key) != value
                       for key, value in policy.subcommand_shortlist.model_dump(mode="json").items()):
                    raise IntegrityError("The ranked labeling cohort does not match the configured shortlist")
            eligible = eligible.loc[eligible["sample_position"] > 0]
        candidates = model_records(eligible, CandidateRecord)
        dispatch_all = "labeling_prefilter" in commands.attrs.get(COMMAND_SELECTION_EVIDENCE, {})
        if dispatch_all and (
            len(candidates) != len(commands) or any(not row.risk_candidates for row in candidates)
            or (policy is not None and policy.screening_enabled)
        ):
            raise IntegrityError("BashGuard matches must all be dispatched without quality screening or sampling")
        if candidates and "source_weight" not in eligible:
            raise IntegrityError("Labeling requires source trust for eligible candidates")
        weights = (
            TypeAdapter(dict[str, SourceWeight]).validate_python(
                dict(zip(eligible["candidate_id"], eligible["source_weight"], strict=True))
            )
            if "source_weight" in eligible
            else {}
        )
        settings = self.mapped.labeling_attempts
        rules = self.mapped.rules
        role_binding = self.execution.nonsecret_binding(self.batch, settings.model)
        replay = self.replay
        if replay is not None and not dispatch_all:
            raise IntegrityError("Filter-only labeling replay requires unsampled BashGuard dispatch")
        matches = replay.matching(candidates, self.mapped, self.batch, role_binding) if replay is not None else {}
        ranks = None
        if self.batch.priority_screen is not None:
            RerankedCommandsTable.validate(commands)
            ranks = [RankedCommand(str(i), str(f), float(s), str(p)) for i, f, s, p in zip(
                eligible["candidate_id"], eligible["priority_family"], eligible["priority_score"], eligible["operation_prefix"],
                strict=True)]
        ranked = RankedLabeling(
            rules,
            settings.model,
            self.batch,
            evidence,
            settings.max_request_bytes,
            execution=self.execution,
            ranks=ranks,
            generation=generation,
        )

        def run_packet(packet: list[CandidateRecord], path: Path) -> list[LabelingAttempt]:
            restored = [replay.restore(row.candidate_id, path) for row in packet
                        if replay is not None and row.candidate_id in matches]
            packet = [row for row in packet if row.candidate_id not in matches]
            if not packet:
                return restored
            prepared = prepare_batch_rows(
                packet,
                rules,
                settings.model,
                self.batch,
                implementation=generation.identity if generation is not None else "live-grounding",
                execution_binding=role_binding,
            )
            return restored + run_prepared_batches(
                packet,
                prepared,
                rules,
                settings.model,
                self.batch,
                path,
                self.execution,
                settings.max_request_bytes,
                generation,
                screen_root=ranked.screen_root,
            )

        outcomes, quota = ranked.run_packets(candidates, weights, [], run_packet, dispatch_all=dispatch_all)
        validate_attempts(candidates, outcomes, rules)
        records: list[dict[str, JsonValue]] = [
            {**attempt.model_dump(mode="json"), "source_weight": weights[attempt.candidate_id]}
            for attempt in outcomes
        ]
        frame = validated_frame(records, LabelingAttemptsTable)
        deferred = sum(
            attempt.failure_code == QUOTA_DEFERRED and attempt.attempt_evidence_reference == QUOTA_RECEIPT
            for attempt in outcomes
        )
        frame.attrs = {
            **commands.attrs,
            "labeling_quota": quota,
            SUPPORT_ATTR: {
                attempt.candidate_id: ranked.verified_support(attempt)
                for attempt in outcomes
                if attempt.status == "success"
            },
            "labeling_coverage": {
                "eligible": len(candidates),
                "success": sum(attempt.status == "success" for attempt in outcomes),
                "failure": sum(attempt.status == "failure" for attempt in outcomes) - deferred,
                "deferred": deferred,
            },
        }
        if self.batch.jury is not None:
            frame.attrs[JURY_BINDING_ATTR] = role_binding
            frame.attrs[JURY_ATTR] = {
                attempt.candidate_id: ranked.row_evidence(attempt, "jury.json")
                for attempt in outcomes
                if attempt.status == "success"
            }
            verify_jury_support(
                frame, expected_binding=role_binding, require_independent_assessment=settings.require_independent_assessment,
            )
            conflicts = {
                attempt.candidate_id: {
                    "claims": ranked.row_evidence(attempt, "claims.json"),
                    "pages": ranked.row_evidence(attempt, "conflict-pages.json"),
                    "grounding": ranked.row_evidence(attempt, "grounding.json"),
                }
                for attempt in outcomes if attempt.failure_code == "pinned_evidence_conflict"
            }
            if conflicts:
                frame.attrs["pinned_evidence_conflicts"] = conflicts
        if replay is not None:
            frame.attrs["labeling_reuse"] = {
                "producer_run": replay.run_id, "producer_digest": replay.digest,
                "generations": matches, "reused": len(matches), "fresh": len(candidates) - len(matches),
                "changed_risks": sorted(replay.changed_risks),
            }
        return frame

    def attempts_for_generation(
        self,
        commands: DataFrame[FilteredCommandsTable] | DataFrame[RerankedCommandsTable],
        evidence: Path,
        checkpoints: LabelingCheckpointCache,
        identity: str,
    ) -> DataFrame[LabelingAttemptsTable]:
        return self.attempts(commands, evidence, LabelingGeneration(checkpoints, identity))
