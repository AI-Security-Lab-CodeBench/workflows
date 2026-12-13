"""Replay rows from an explicitly pinned successful labeling materialization."""

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
from dagster import DagsterEventType, DagsterInstance, DagsterRunStatus, EventLogRecord, JsonMetadataValue
from pydantic import TypeAdapter

from codebench_pipeline.batch_labeling import prepare_batch_rows
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import LabelingAttemptsTable, model_records
from codebench_pipeline.dataset_records import CandidateRecord, index_records
from codebench_pipeline.finalization_cache_reuse import materialization_attempt_succeeded
from codebench_pipeline.finalization_publication import (
    FINALIZATION_PUBLICATION_METADATA,
    FinalizationPublicationV1,
)
from codebench_pipeline.labeling_checkpoint_io import LABELING_ATTEMPTS, labeling_generation_identity
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.stage_implementation import processing_versions
from codebench_pipeline.storage import IntegrityError, fingerprint

REPLAY_TAG: Final = "codebench/labeling_reuse_run"
_STRINGS: Final = TypeAdapter(dict[str, str])


def policy_pins(config: GuardedLabelingConfig) -> dict[str, str]:
    shared = config.model_copy(update={"rules": config.rules.shared_rules()})
    return {"shared": fingerprint(shared.model_dump(mode="json")), **config.rules.hint_pins()}


def scoped_policy_source(
    instance: DagsterInstance, materialization: EventLogRecord | None, config: GuardedLabelingConfig,
) -> str | None:
    """Only a successful prior generation with a purely local policy delta is automatic."""
    if materialization is None or config.labeling_attempts.batch.jury is not None:
        return None
    asset = materialization.asset_materialization
    if asset is None or not isinstance(pins := asset.metadata.get("labeling_policy_pins"), JsonMetadataValue):
        return None
    previous = _STRINGS.validate_python(pins.value)
    current = policy_pins(config)
    if previous.keys() != current.keys() or previous["shared"] != current["shared"] or previous == current:
        return None
    run = instance.get_run_by_id(materialization.run_id)
    return materialization.run_id if run is not None and run.status == DagsterRunStatus.SUCCESS else None


@dataclass(frozen=True)
class LabelingReplay:
    run_id: str
    digest: str
    partition: str
    signature: str
    generations: dict[str, str]
    attempts: dict[str, LabelingAttempt]
    row_files: dict[str, list[str]]
    conversations: dict[str, list[str]]
    directory: Path
    changed_risks: frozenset[str]

    def matching(
        self, candidates: list[CandidateRecord], config: GuardedLabelingConfig,
        batch: BatchLabelingConfig, binding: str | None,
    ) -> dict[str, str]:
        """Check model-visible inputs under each original receipt's generation."""
        groups: dict[str, list[CandidateRecord]] = defaultdict(list)
        path = batch.require_capacity().expected_model_path if batch.uses_guarded_transport else None
        generation = labeling_generation_identity(self.partition, self.signature, path)
        for row in candidates:
            previous = self.attempts.get(row.candidate_id)
            if self.changed_risks.intersection(row.risk_candidates):
                continue
            if previous and previous.label and previous.label.risk_id in self.changed_risks:
                continue
            if previous is not None and row.model_dump() == previous.model_dump(include=set(CandidateRecord.model_fields)):
                groups[self.generations.get(row.candidate_id, generation)].append(row)
        matches: dict[str, str] = {}
        for generation, group in groups.items():
            prepared = prepare_batch_rows(group, config.rules, config.labeling_attempts.model, batch,
                                          implementation=generation, execution_binding=binding)
            for identity, item in prepared.items():
                if item.fingerprint != self.attempts[identity].row_input_fingerprint:
                    raise IntegrityError("Pinned labeling row differs from its current runtime or policy")
                matches[identity] = generation
        return matches

    def restore(self, identity: str, packet: Path) -> LabelingAttempt:
        attempt = self.attempts[identity]
        row_dir = f"label/{hashlib.sha256(identity.encode()).hexdigest()}"
        if attempt.attempt_evidence_reference != f"{row_dir}/receipt.json":
            raise IntegrityError("Pinned labeling row has no individual evidence receipt")
        files = {name: (self.directory / name).read_bytes() for name in self.row_files[row_dir]}
        receipt = json.loads(files[attempt.attempt_evidence_reference])
        if (
            receipt.get("candidate_id") != identity
            or receipt.get("row_input_fingerprint") != attempt.row_input_fingerprint
            or receipt.get("documentation_manifest_digest") != attempt.documentation_manifest_digest
            or receipt.get("status") != attempt.status
            or LabelingAttempt.model_validate_json(files[f"{row_dir}/response.json"]) != attempt
        ):
            raise IntegrityError("Pinned row receipt differs from the admitted attempt")
        conversation = self.conversations.get(receipt["conversation_id"])
        if not conversation:
            raise IntegrityError("Pinned label lacks its original conversation")
        for name in conversation:
            files[name.split("/", 2)[2]] = (self.directory / name).read_bytes()
        for name, body in files.items():
            destination = packet / name
            destination.parent.mkdir(exist_ok=True, parents=True)
            with destination.open("xb") as stream:
                stream.write(body)
        return attempt


def load_labeling_replay(
    instance: DagsterInstance, run_id: str, partition: str, tables: DataFrameIOManager,
    config: GuardedLabelingConfig, directory: Path,
) -> LabelingReplay:
    run = instance.get_run_by_id(run_id)
    if run is None or run.status != DagsterRunStatus.SUCCESS:
        raise IntegrityError("Labeling reuse requires a successful pinned run")
    records = [
        r for r in instance.get_records_for_run(run_id, of_type=DagsterEventType.ASSET_MATERIALIZATION).records
        if r.asset_key == LABELING_ATTEMPTS and r.asset_materialization is not None
        and r.asset_materialization.partition == partition
    ]
    if len(records) != 1 or (asset := records[0].asset_materialization) is None:
        raise IntegrityError("Pinned run must identify one labeling materialization for this partition")
    meta = asset.metadata
    admission = meta.get(FINALIZATION_PUBLICATION_METADATA)
    if not isinstance(admission, JsonMetadataValue):
        raise IntegrityError("Pinned labeling output lacks immutable publication metadata")
    pub = FinalizationPublicationV1.model_validate(admission.value)
    if (
        pub.step_attempt.run_id != run_id or pub.step_attempt.step_key != records[0].event_log_entry.step_key
        or pub.output.digest != meta["codebench/content_digest"].value
        or pub.registration_digest != meta["codebench/registration_digest"].value
        or pub.input_signature != meta["input_fingerprint"].value
        or not materialization_attempt_succeeded(instance, records[0], output_name="result",
                                                 retry_number=pub.step_attempt.retry_number,
                                                 manager_keys=frozenset({"finalization_table_io_manager"}))
    ):
        raise IntegrityError("Pinned labeling output does not match the successful producer")
    prefix = f"{partition}/labeling_attempts/{pub.input_signature}/{pub.artifact_attempt}"
    index = tables.read_evidence(f"{prefix}/evidence-index.json")
    if hashlib.sha256(index).hexdigest() != pub.receipt_index_digest:
        raise IntegrityError("Pinned labeling receipt index differs from its publication")
    evidence = json.loads(index)
    if evidence != meta["evidence"].value or evidence.get("attempt") != pub.artifact_attempt:
        raise IntegrityError("Pinned labeling index differs from the admitted attempt")
    changed_risks: frozenset[str] = frozenset()
    if evidence["config"] != config.model_dump(mode="json"):
        previous = GuardedLabelingConfig.model_validate_json(json.dumps(evidence["config"]))
        pins = meta.get("labeling_policy_pins")
        if (
            previous.model_dump(mode="json") != evidence["config"]
            or not isinstance(pins, JsonMetadataValue) or pins.value != policy_pins(previous)
            or previous.labeling_attempts != config.labeling_attempts
            or previous.rules.shared_rules() != config.rules.shared_rules()
            or config.labeling_attempts.batch.jury is not None
        ):
            raise IntegrityError("Pinned labeling settings differ from the requested policy")
        old_pins = previous.rules.hint_pins()
        changed_risks = frozenset(k for k, v in config.rules.hint_pins().items() if old_pins[k] != v)
        if not changed_risks:
            raise IntegrityError("Pinned labeling settings differ outside the scoped policy pins")
    # Compare the model request builder and the actual inference/grounding loop,
    # independent of collection, packet membership and the replay adapter itself.
    runtime_file = "codebench_pipeline/labeling_runtime.py"
    if evidence["implementation"].get(runtime_file) != tables.implementation_source.digest(runtime_file):
        raise IntegrityError("Pinned labeling runtime binding differs")
    for symbol in ("prepare_batch_rows", "run_prepared_batches"):
        current = processing_versions("labeling_attempts", tables.implementation_source.read,
                                      root=("batch_labeling", symbol))
        if any(evidence["stage_implementation"].get(key) != value for key, value in current.items()):
            raise IntegrityError("Pinned labeling model implementation differs")
    frame = tables.read_version(pub.output)
    if not isinstance(frame, pd.DataFrame):
        raise IntegrityError("Pinned labeling output is not a table")
    attempts = index_records(model_records(LabelingAttemptsTable.validate(frame), LabelingAttempt))
    rows: dict[str, list[str]] = defaultdict(list)
    conversations: dict[str, list[str]] = defaultdict(list)
    receipts = _STRINGS.validate_python(evidence["receipts"])
    for name in receipts:
        parts = name.split("/")
        if any(not p or p in {".", ".."} or "\\" in p for p in parts):
            raise IntegrityError("Invalid path in labeling receipt index")
        if len(parts) == 3 and parts[0] == "label" and re.fullmatch(r"[a-f0-9]{64}", parts[1]):
            rows["/".join(parts[:2])].append(name)
        if len(parts) >= 5 and parts[0] == "ranked-packets" and parts[2] == "batches":
            conversations[parts[3]].append(name)

    def stage_file(name: str) -> None:
        key = f"{prefix}/{name}"
        if receipts[name] != tables.object_store().uri(f"evidence/{hashlib.sha256(key.encode()).hexdigest()}"):
            raise IntegrityError("Archived labeling receipt is outside its producer's namespace")
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(tables.read_evidence(key))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(stage_file, (name for group in (*rows.values(), *conversations.values()) for name in group)):
            pass

    return LabelingReplay(
        run_id, pub.output.digest, partition, pub.input_signature,
        _STRINGS.validate_python(frame.attrs.get("labeling_reuse", {}).get("generations", {})),
        attempts, rows, conversations, directory, changed_risks,
    )
