"""Run fresh Qwen/Luna ReAct arms, without access to scoring references."""

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from codebench_pipeline.batch_labeling_config import JuryConfig
from codebench_pipeline.dataset_config import AnnotationConfig
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.dataset_registry import read_registered_spec
from codebench_pipeline.keenable_provider import KeenableCredentials
from codebench_pipeline.labeling_eval import EvaluationCohort, run_evaluation
from codebench_pipeline.labeling_react_outputs import export_arms
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.storage import IntegrityError


class InputPin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str

    def read(self) -> bytes:
        if self.path.is_symlink():
            raise IntegrityError("Evaluation input cannot be a symbolic link")
        raw = self.path.read_bytes()
        if sha256(raw).hexdigest() != self.sha256:
            raise IntegrityError("Evaluation input hash mismatch")
        return raw


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    cohort: InputPin
    spec: InputPin
    candidates: InputPin
    qwen_annotation: InputPin
    luna_producer: ModelConfig
    luna_judge: ModelConfig
    grounding_home: Path
    out: Path


@dataclass(frozen=True, slots=True)
class Experiment:
    plan: ExperimentPlan
    cohort: EvaluationCohort
    qwen: AnnotationConfig
    jury: AnnotationConfig
    luna: AnnotationConfig
    cohort_raw: bytes
    spec_raw: bytes

    @classmethod
    def prepare(cls, plan: ExperimentPlan, *, expected_rows: int = 100) -> "Experiment":
        cohort_raw, spec_raw = plan.cohort.read(), plan.spec.read()
        cohort = EvaluationCohort.model_validate_json(cohort_raw)
        spec = read_registered_spec(spec_raw)
        frozen = tuple(
            CandidateRecord.model_validate_json(raw) for raw in plan.candidates.read().splitlines()
        )
        candidates = tuple(record.candidate() for record in cohort.records)
        indexed = {candidate.candidate_id: candidate for candidate in frozen}
        ids = {candidate.candidate_id for candidate in candidates}
        if (
            cohort.dataset != spec.dataset_id
            or len(frozen) != len(indexed)
            or len(candidates) != len(ids)
            or len(ids) != expected_rows
            or ids != indexed.keys()
            or any(candidate != indexed[candidate.candidate_id] for candidate in candidates)
            or any(record.split != "heldout" or record.seed_documentation for record in cohort.records)
        ):
            raise IntegrityError("Evaluation cohort differs from the original heldout starting rows")
        qwen = AnnotationConfig.model_validate_json(plan.qwen_annotation.read())
        batch = qwen.batch
        if (
            batch is None
            or batch.inference_mode != "plain"
            or batch.labeler_model is not None
            or batch.jury is not None
            or batch.capacity is not None
            or qwen.model.provider != "openai_compatible"
            or qwen.model.base_url is None
        ):
            raise IntegrityError("Expected the approved ordinary plain Qwen annotation")
        for role in (plan.luna_producer, plan.luna_judge):
            url = urlsplit(role.base_url or "")
            if (
                role.provider != "openai_compatible"
                or role.structured_output != "json_schema"
                or url.scheme != "http"
                or url.hostname not in {"127.0.0.1", "::1"}
                or url.port is None
                or url.port < 1024
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or url.path.rstrip("/") != "/v1"
                or not role.api_key_env
                or role.model != "gpt-6-luna"
                or role.model == qwen.model.model
            ):
                raise IntegrityError(
                    "Luna roles require explicit credentials and a loopback-only strict proxy"
                )
        if (plan.luna_producer.max_output_tokens, plan.luna_producer.temperature) != (
            qwen.model.max_output_tokens,
            qwen.model.temperature,
        ):
            raise IntegrityError("Luna producer sampling and output budget must match the Qwen control")
        names = (qwen.model.api_key_env, plan.luna_producer.api_key_env, plan.luna_judge.api_key_env)
        named = tuple(name for name in names if name is not None)
        if len(set(named)) != len(named) or any("KEENABLE" in name.upper() for name in named):
            raise IntegrityError("Producer, judge and grounding credential names must be separate")
        jury = batch.model_copy(
            update={"jury": JuryConfig(model=plan.luna_judge, max_reconciliation_rounds=2)}
        )
        luna = batch.model_copy(update={"labeler_model": plan.luna_producer})
        return cls(
            plan,
            cohort,
            qwen,
            qwen.model_copy(update={"batch": jury}),
            qwen.model_copy(update={"batch": luna}),
            cohort_raw,
            spec_raw,
        )

    def runtimes(self, lookup: Callable[[str], str | None]) -> tuple[LabelingRuntime, LabelingRuntime]:
        batch = self.qwen.batch
        if batch is None:
            raise IntegrityError("Experiment has no grounding configuration")
        home = self.plan.grounding_home
        for directory in (home, home / "keenable-admission", self.plan.out.parent):
            stat = directory.stat()
            if (
                not directory.is_dir()
                or directory.resolve() != directory
                or stat.st_uid != os.getuid()
                or stat.st_mode & 0o777 != 0o700
            ):
                raise IntegrityError("Evaluation requires private caller-owned host directories")
        names = {
            batch.grounding.keenable_api_key_env,
            "KEENABLE_ORG",
            *(f"KEENABLE_API_KEY_{index}" for index in range(1, 65)),
            *(f"KEENABLE_ORG_{index}" for index in range(1, 65)),
        }
        grounding = {name: value for name in names if (value := lookup(name))}
        pool = KeenableCredentials.bind(grounding.get(batch.grounding.keenable_api_key_env), grounding.get)
        if len(pool.organizations) != 1:
            raise IntegrityError(
                "Expected one explicitly bound Keenable organization and shared admission ledger"
            )
        role_names = (
            self.qwen.model.api_key_env,
            self.plan.luna_judge.api_key_env,
            self.plan.luna_producer.api_key_env,
        )
        keys: dict[str, str] = {}
        for name in role_names:
            if name is None:
                continue
            value = lookup(name)
            if not value or value in keys.values() or pool.contains(value):
                raise IntegrityError("Model roles require independent caller-supplied credentials")
            keys[name] = value
        jury_names = {name for name in role_names[:2] if name is not None}
        solo_names = {name for name in role_names[2:] if name is not None}
        return (
            LabelingRuntime(home, (grounding | {name: keys[name] for name in jury_names}).get),
            LabelingRuntime(home, (grounding | {name: keys[name] for name in solo_names}).get),
        )

    def run(self, lookup: Callable[[str], str | None]) -> None:
        if {"http", "https", "all"} & getproxies().keys():
            raise IntegrityError("Run with a clean environment without client-side HTTP proxies")
        jury_runtime, solo_runtime = self.runtimes(lookup)
        out = self.plan.out
        out.mkdir(mode=0o700, exist_ok=False)
        inputs = out / "inputs"
        inputs.mkdir(mode=0o700)
        for name, raw in (("cohort.json", self.cohort_raw), ("spec.json", self.spec_raw)):
            with (inputs / name).open("xb") as stream:
                _ = stream.write(raw)
        for name, annotation, runtime, concurrency in (
            ("J", self.jury, jury_runtime, 32),
            ("S", self.luna, solo_runtime, None),
        ):
            path = inputs / f"{name}-annotation.json"
            with path.open("x", encoding="utf-8") as stream:
                _ = stream.write(annotation.model_dump_json())
            result = run_evaluation(
                inputs / "cohort.json", path, out / name, "heldout", concurrency, runtime=runtime
            )
            if result.get("status") != "completed":
                raise IntegrityError("Native evaluation did not produce a complete terminal arm")
        export_arms(out, self.cohort, read_registered_spec(self.spec_raw).rules)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("plan", type=Path)
    _ = parser.add_argument(
        "--execute", action="store_true", help="explicit host authorization for model and tool calls"
    )
    args = vars(parser.parse_args())
    path = TypeAdapter(Path).validate_python(args["plan"])
    execute = TypeAdapter(bool).validate_python(args["execute"], strict=True)
    _ = os.umask(0o077)
    try:
        experiment = Experiment.prepare(ExperimentPlan.model_validate_json(path.read_bytes()))
    except ValidationError:
        raise IntegrityError("Invalid experiment plan or input payload") from None
    if execute:
        experiment.run(os.environ.get)
    else:
        print("Offline preflight passed; no calls made.")


if __name__ == "__main__":
    main()
