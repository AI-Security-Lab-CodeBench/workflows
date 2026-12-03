from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling import BatchExecution, annotate_batches_bound, screen_quality_packet
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.command_shortlist import RankedCommand, score_operations
from codebench_pipeline.dataset_finalization import normalized_command
from codebench_pipeline.dataset_records import CandidateRecord, index_records, routing
from codebench_pipeline.labeling_outcomes import LabelingAttempt, failed_attempt, validate_attempts
from codebench_pipeline.labeling_quality import SCREEN_CONTRACT
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.repository_config import SourceWeight
from codebench_pipeline.review_policy import requires_human_review
from codebench_pipeline.storage import IntegrityError, digest, fingerprint

SUBRISK_QUOTA: Final = 250
QUOTA_DEFERRED: Final = "quota_deferred"
QUALITY_DEFERRED: Final = "quality_deferred"
QUOTA_RECEIPT: Final = "labeling-quota.json"
_WEIGHTS: Final = TypeAdapter(dict[str, SourceWeight])
_RECEIPT: Final = TypeAdapter(dict[str, JsonValue])


def priority_packets(
    ranks: list[RankedCommand], candidates: dict[str, CandidateRecord], weights: dict[str, SourceWeight],
    credits: dict[str, dict[str, str]], concurrency: int, target: int,
) -> Iterator[list[CandidateRecord]]:
    queues = defaultdict[str, deque[RankedCommand]](deque)
    for row in sorted(ranks, key=lambda row: (-row.score, -weights[row.identity], row.identity)):
        queues[row.family].append(row)
    while queues:
        deficits = {risk: target - len(ids) for risk, ids in credits.items() if len(ids) < target}
        if not deficits:
            # Reconcile the untouched tail without screening or grounding it.
            yield [candidates[row.identity] for queue in queues.values() for row in queue]
            return
        packet: list[CandidateRecord] = []
        reserved = Counter[str]()

        def priority(family: str) -> tuple[bool, int, float, float, str]:
            row = queues[family][0]
            return (family not in deficits, reserved[family] - deficits.get(family, 0),
                    -row.score, -weights[row.identity], row.identity)

        for _ in range(min(concurrency, min(deficits.values()))):
            if not queues:
                break
            family = min(queues, key=priority)
            row = queues[family].popleft()
            packet.append(candidates[row.identity])
            reserved[family] += 1
            if not queues[family]:
                del queues[family]
        yield packet


@dataclass(frozen=True, slots=True)
class RankedLabeling:
    rules: LabelingRules
    model: ModelConfig
    config: BatchLabelingConfig
    out: Path
    maximum_context_characters: int
    execution: BatchExecution = BatchExecution(None)

    def _commit_packet_evidence(self, packet_path: Path) -> None:
        root = self.out.resolve()
        packet_rows = root / packet_path / "label"
        row_root = root / "label"
        if (
            not packet_rows.is_relative_to(root / "ranked-packets")
            or packet_rows.resolve() != packet_rows
            or row_root.resolve() != row_root
        ):
            raise IntegrityError("Labeling evidence directories cannot be links")
        if packet_rows.is_dir():
            directories = tuple(packet_rows.iterdir())
            if any(
                directory.is_symlink()
                or not directory.is_dir()
                or any(entry.is_symlink() for entry in directory.rglob("*"))
                for directory in directories
            ):
                raise IntegrityError("Packet labeling evidence must contain unlinked row directories")
            row_root.mkdir(exist_ok=True)
            for directory in directories:
                directory.rename(row_root / directory.name)

    def verified_support(self, attempt: LabelingAttempt) -> str:
        return self.row_evidence(attempt, "verified.json")

    def row_evidence(self, attempt: LabelingAttempt, name: Literal["verified.json", "jury.json"]) -> str:
        root = self.out.resolve()
        path = (root / attempt.attempt_evidence_reference).with_name(name).resolve()
        if not path.is_relative_to(root / "label"):
            raise IntegrityError("Verified labeling support is outside the attempt workspace")
        return path.read_text(encoding="utf-8")

    def run(
        self,
        candidates: list[CandidateRecord],
        weights: dict[str, SourceWeight],
        source_failures: list[LabelingAttempt],
    ) -> tuple[list[LabelingAttempt], dict[str, JsonValue]]:
        def run_packet(packet: list[CandidateRecord], path: Path) -> list[LabelingAttempt]:
            return annotate_batches_bound(
                packet,
                self.rules,
                self.model,
                self.config,
                path,
                maximum_context_characters=self.maximum_context_characters,
                execution=self.execution,
            )

        return self.run_packets(candidates, weights, source_failures, run_packet)

    def run_packets(
        self,
        candidates: list[CandidateRecord],
        weights: dict[str, SourceWeight],
        source_failures: list[LabelingAttempt],
        run_packet: Callable[[list[CandidateRecord], Path], list[LabelingAttempt]],
    ) -> tuple[list[LabelingAttempt], dict[str, JsonValue]]:
        weights = _WEIGHTS.validate_python(weights)
        all_candidates = [*candidates, *source_failures]
        indexed = index_records(all_candidates)
        if weights.keys() != indexed.keys():
            raise IntegrityError("Source trust must cover the exact eligible candidates")

        credits: dict[str, dict[str, str]] = {risk.id: {} for risk in self.rules.risks}
        routes: dict[str, frozenset[str]] = {}
        for candidate in all_candidates:
            try:
                routes[candidate.candidate_id] = frozenset(routing(candidate, self.rules))
            except ValueError:
                routes[candidate.candidate_id] = frozenset()
        scope_candidates: dict[str, JsonValue] = {}
        for identity, allowed in routes.items():
            route_ids: list[JsonValue] = list(sorted(allowed))
            scope_candidate: dict[str, JsonValue] = {
                "candidate": indexed[identity].model_dump_json(),
                "weight": weights[identity],
                "eligible_risk_ids": route_ids,
            }
            scope_candidates[identity] = scope_candidate
        policy = self.config.priority_screen
        target = policy.target_per_subrisk if policy is not None else SUBRISK_QUOTA
        scope = fingerprint(
            {
                "category": self.rules.category_id,
                "quota": target,
                "risk_hints_advisory": True,
                "candidates": scope_candidates,
            }
        )

        tiers: Iterable[Iterable[CandidateRecord]]
        priorities: dict[str, RankedCommand] = {}
        screen_counts = Counter[str]()
        screen_file = self.out / "quality-screens.jsonl"
        if policy is None:
            tiers = (tier for _, tier in groupby(
                sorted(candidates, key=lambda row: (-weights[row.candidate_id], row.candidate_id)),
                key=lambda row: weights[row.candidate_id],
            ))
        else:
            if policy.queries.keys() != credits.keys():
                raise IntegrityError("Priority ranking queries must cover the configured subrisks exactly")
            self.out.mkdir(parents=True, exist_ok=True)
            screen_file.touch(exist_ok=False)
            ranks = score_operations([row.model_dump(mode="json") for row in candidates], policy).ranked
            priorities = {row.identity: row for row in ranks}
            tiers = priority_packets(ranks, index_records(candidates), weights, credits, self.config.row_concurrency, target)
            scope = fingerprint({"scope": scope, "contract": SCREEN_CONTRACT, "ranking": policy.model_dump(mode="json")})
        outcomes = index_records(source_failures)
        scheduled = 0
        deferred_ids: set[str] = set()
        packet_count = 0

        def commit_packet(packet_path: Path, attempts: list[LabelingAttempt]) -> None:
            self._commit_packet_evidence(packet_path)
            for attempt in attempts:
                identity = attempt.candidate_id
                reference = Path(attempt.attempt_evidence_reference)
                outcomes[identity] = (
                    attempt
                    if reference.parts[0] == "label"
                    else attempt.model_copy(
                        update={"attempt_evidence_reference": (packet_path / reference).as_posix()}
                    )
                )
                label = attempt.label
                if (
                    label is not None
                    and label.decision == "accept"
                    and label.risk_id in credits
                    and not requires_human_review(label)
                ):
                    credited = credits[label.risk_id]
                    if len(credited) < target:
                        credited.setdefault(normalized_command(attempt.command), identity)

        quality_deferred: set[str] = set()
        def screen_packet(packet: list[CandidateRecord], packet_path: Path) -> list[CandidateRecord]:
            ratings = screen_quality_packet(
                packet, self.rules, self.model, self.config, self.execution,
                self.maximum_context_characters, self.out / packet_path / "screen",
            )
            admitted: list[CandidateRecord] = []
            with screen_file.open("ab") as stream:
                for row, rating in zip(packet, ratings, strict=True):
                    identity = row.candidate_id
                    rank = priorities[identity]
                    record: dict[str, JsonValue] = {
                        "candidate_id": identity, "packet": packet_count, "retrieval_family": rank.family,
                        "operation_prefix": rank.shape, "priority_score": rank.score,
                        **rating.model_dump(mode="json"),
                    }
                    stream.write(_RECEIPT.dump_json(record) + b"\n")
                    screen_counts[rating.quality] += 1
                    if rating.worth_grounding:
                        admitted.append(row)
                    else:
                        quality_deferred.add(identity)
                        outcomes[identity] = failed_attempt(
                            row, QUALITY_DEFERRED, rating.reason, [],
                            fingerprint({"screen": record, "scope": scope}), QUOTA_RECEIPT,
                        )
            return admitted

        for tier in tiers:
            pending = deque(tier)
            while pending:
                packet: list[CandidateRecord] = []
                reservations = Counter[str]()
                while pending and len(packet) < self.config.row_concurrency:
                    candidate = pending[0]
                    identity = candidate.candidate_id
                    if not routes[identity]:
                        pending.popleft()
                        outcomes[identity] = failed_attempt(
                            candidate,
                            "routing_unverified",
                            "Supplied risk hints do not match the configured taxonomy.",
                            [],
                            fingerprint({"quota_scope": scope, "candidate_id": identity}),
                            QUOTA_RECEIPT,
                        )
                        continue
                    open_routes = {
                        risk for risk in credits if len(credits[risk]) < target
                    }
                    if not open_routes:
                        pending.popleft()
                        deferred_ids.add(identity)
                        outcomes[identity] = failed_attempt(
                            candidate,
                            QUOTA_DEFERRED,
                            "All configured subrisk quotas were already met; no labeling was scheduled.",
                            [],
                            fingerprint({"quota_scope": scope, "candidate_id": identity}),
                            QUOTA_RECEIPT,
                        )
                        continue
                    if any(len(credits[risk]) + reservations[risk] >= target for risk in open_routes):
                        break
                    pending.popleft()
                    reservations.update(open_routes)
                    packet.append(candidate)
                if packet:
                    packet_count += 1
                    packet_path = Path("ranked-packets") / f"{packet_count:06}"
                    if policy is not None:
                        packet = screen_packet(packet, packet_path)
                    if not packet:
                        continue
                    scheduled += len(packet)
                    attempts = run_packet(packet, self.out / packet_path)
                    validate_attempts(packet, attempts, self.rules)
                    by_id = index_records(attempts)
                    commit_packet(packet_path, [by_id[row.candidate_id] for row in packet])

        failures = Counter(
            attempt.failure_code
            for attempt in outcomes.values()
            if attempt.status == "failure" and attempt.candidate_id not in deferred_ids
            and attempt.candidate_id not in quality_deferred
        )
        verified = sum(attempt.status == "success" for attempt in outcomes.values())
        blocked = failures.total()
        failure_counts: dict[str, JsonValue] = dict(sorted(failures.items()))
        subrisks: dict[str, JsonValue] = {}
        for risk, credited in sorted(credits.items()):
            remaining = target - len(credited)
            summary: dict[str, JsonValue] = {
                "eligible_candidates": len(indexed),
                "scheduled_candidates": scheduled,
                "deferred_candidates": len(deferred_ids),
                "source_unverified_candidates": len(source_failures),
                "verified_candidates": verified,
                "blocked_candidates": blocked,
                "failure_counts": failure_counts,
                "credited_candidates": list(credited.values()),
                "remaining_to_target": remaining,
                "shortage": None if blocked and remaining else remaining,
                "state": "target_met" if not remaining else "scope_blocked" if blocked else "scope_exhausted",
            }
            subrisks[risk] = summary
        receipt: dict[str, JsonValue] = {
            "category_id": self.rules.category_id,
            "eligible_scope_fingerprint": scope,
            "target_per_subrisk": target,
            "unverified_route_count": sum(not allowed for allowed in routes.values()),
            "subrisks": subrisks,
        }
        if policy is not None:
            receipt.update(
                screen_contract=SCREEN_CONTRACT, screened_candidates=screen_counts.total(),
                quality_counts=dict(screen_counts), quality_screen_reference=screen_file.name,
                screens_sha256=digest(screen_file), quality_deferred=len(quality_deferred),
                quota_deferred=len(deferred_ids), grounded_candidates=scheduled,
            )
        result = [outcomes[identity] for identity in indexed]
        validate_attempts(
            [
                CandidateRecord.model_validate(
                    candidate.model_dump(include=set(CandidateRecord.model_fields))
                )
                for candidate in all_candidates
            ],
            result,
            self.rules,
        )
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / QUOTA_RECEIPT).write_bytes(_RECEIPT.dump_json(receipt, indent=2))
        return result, receipt
