"""Measure a deployed pattern capturer. Run with the repository's Python environment."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class TrialError(RuntimeError):
    """Diagnostic safe to print without including a private request or row."""


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Candidate(Reply):
    witness: str
    spec: dict[str, Any]


class BusinessForm(Reply):
    operation: str = Field(min_length=1)
    boundary: str = Field(min_length=1)
    variants: dict[str, list[str]] = Field(min_length=1, description="Variant name to observed in-scope row IDs only.")
    contrasts: list[str] = Field(description="Out-of-scope row IDs only. Put explanations in boundary.")


class Discovery(Reply):
    batch: int
    rationale: str = Field(min_length=1)
    proposals: list[Candidate] = Field(max_length=16)
    forms: list[BusinessForm]


class Search(Reply):
    batch: int
    queries: list[dict[str, Any]] = Field(min_length=1, max_length=2)


class Review(Reply):
    batch: int
    span_id: str
    unreadable_ids: list[str]
    advice: str = Field(min_length=1)
    # One list per blind form, in discovery order. A family can span batches.
    form_requirement_ids: list[list[str]]


class Proposal(Reply):
    batch: int
    span_id: str
    hypothesis: str = Field(min_length=1)
    change: str = Field(min_length=1)
    prediction: str = Field(min_length=1)


def command(args: list[str], payload: str = "", *, timeout: int = 300) -> str:
    result = subprocess.run(args, input=payload, text=True, capture_output=True, timeout=timeout, cwd=ROOT)
    if result.returncode:
        # stderr can include raw evidence, HTTP requests or provider errors.
        raise TrialError(f"{args[0]} {args[1]} exited {result.returncode}")
    return result.stdout.strip()


def write(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        json.dump(value, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def agent[T: Reply](
    name: Literal["judge", "tuner"], phase: str, packet: dict[str, Any], reply: type[T], path: Path,
) -> T:
    if path.exists():
        return reply.model_validate_json(path.read_bytes())
    prompt = json.dumps({"phase": phase, "input": packet, "response_schema": reply.model_json_schema()})
    raw = command(["opencode", "run", "--archived", "--agent", name, "--model", "openai/gpt-6.2-astra#high",
                   "--format", "json",
                   "Use the supplied JSON packet. Return only the specified JSON object."], prompt)
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    write(path.with_suffix(".events.json"), events)
    if not events or events[-1]["type"] != "step_finish" or events[-1]["part"]["reason"] != "stop":
        raise ValueError(f"{name} did not finish normally")
    text = "\n".join(e["part"]["text"] for e in events if e["type"] == "text")
    validated = reply.model_validate_json(text)
    write(path, validated.model_dump())
    return validated


def join_batches(data: dict[str, Any], trace: dict[str, Any]) -> list[dict[str, Any]]:
    capture = data["capture"]
    requirements = {r["id"]: r for r in capture["requirements"]}
    batches: list[dict[str, Any]] = []
    seen: set[str] = set()
    if trace["state"] != "OK" or not capture["runs"] or len(trace["batches"]) != len(capture["runs"]):
        raise ValueError("Incomplete capture trace")
    for number, run in enumerate(capture["runs"], 1):
        batch = trace["batches"][str(number)]
        ids = batch["ids"]
        calls = batch["calls"]
        model_calls = [c for c in calls if c["name"].startswith("LLM: ")]
        if any(c["request_model"] != run["model"] or c["response_model"] != run["model"]
               or c["temperature"] != data["temperature"] for c in model_calls):
            raise ValueError(f"Measured model or temperature disagrees with capture settings for batch {number}")
        if (run["status"] != "finished" or not run["request_sha256"]
                or len(model_calls) != len(run["request_sha256"])
                or seen.intersection(ids) or len(set(ids)) != len(ids)):
            raise ValueError(f"Incomplete or ambiguous call evidence for batch {number}")
        retained = [requirements[rid] for rid in ids]
        for req in retained:
            receipt = req["receipt"]
            if (not req.get("requirement_text") or req.get("spec_version") not in (1, 2, 3)
                    or not receipt["positive_ids"] or receipt["counterexample_ids"]
                    or receipt["train_digest"] != capture["train_digest"]
                    or receipt["rows_scanned"] != capture["train_rows"]
                    or not req["witnesses"]
                    or any(w["id"] not in receipt["positive_ids"] for w in req["witnesses"])):
                raise ValueError(f"Unverified requirement {req['id']}")
        seen.update(ids)
        batches.append({"batch": number, "rows": batch["rows"], "requirements": retained, "calls": calls})
    if seen != set(requirements):
        raise ValueError("Persisted requirements disagree with accepted IDs in MLflow")
    return batches


def check_citation(batch: dict[str, Any], number: int, span: str) -> None:
    if number != batch["batch"] or span not in {c["id"] for c in batch["calls"]}:
        raise ValueError("Agent cited an unknown batch or call span")


def assess_form(form: BusinessForm, ids: list[str], receipts: dict[str, Any]) -> dict[str, Any]:
    if len(set(ids)) != len(ids) or set(ids) - receipts.keys():
        raise ValueError("Invalid requirement IDs for a business form")
    matched: set[str] = set()
    unknown: set[str] = set()
    for rid in ids:
        matched.update(receipts[rid]["positive_ids"])
        unknown.update(receipts[rid]["unknown_ids"])
    expected = {row for rows in form.variants.values() for row in rows}
    contrasts = set(form.contrasts)
    unknown -= matched
    missed = expected - matched - unknown
    false_positives = contrasts & matched
    unresolved = (expected | contrasts) & unknown
    if missed or false_positives:
        status = "observed_gap"
    elif unresolved or len(form.variants) < 2 or not contrasts:
        status = "insufficient_evidence"
    else:
        status = "supported_on_sample"
    return {
        **form.model_dump(), "requirement_ids": ids, "status": status,
        "matched_by_requirement": {rid: sorted(expected.intersection(receipts[rid]["positive_ids"])) for rid in ids},
        "matched_by_variant": {name: sorted(matched.intersection(rows)) for name, rows in form.variants.items()},
        "missed": sorted(missed), "false_positives": sorted(false_positives),
        "excluded_contrasts": sorted(contrasts - matched - unknown), "unknown": sorted(unresolved),
    }


def resolve_discovery(discovery: Discovery, number: int, refs: dict[str, str]) -> Discovery:
    if discovery.batch != number:
        raise ValueError("Wrong batch number")

    def row_id(ref: str) -> str:
        if ref not in refs:
            raise ValueError("Copy the row ID exactly; do not append an explanation")
        return refs[ref]

    proposals = [p.model_copy(update={"witness": row_id(p.witness)}) for p in discovery.proposals]
    forms: list[BusinessForm] = []
    for form in discovery.forms:
        variants = {name: [row_id(r) for r in rows] for name, rows in form.variants.items()}
        contrasts = [row_id(r) for r in form.contrasts]
        cited = [r for rows in [*variants.values(), contrasts] for r in rows]
        if not all(variants.values()) or len(set(cited)) != len(cited):
            raise ValueError("Use each row once per form and at least one row per variant")
        forms.append(form.model_copy(update={"variants": variants, "contrasts": contrasts}))
    return discovery.model_copy(update={"proposals": proposals, "forms": forms})


def inspect(args: argparse.Namespace) -> dict[str, Any]:
    directory = Path(args.trial_dir).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_mode & 0o077:
        raise TrialError("Trial directory must be private (mode 0700)")
    with (directory / "trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise TrialError("This trial is already running") from None
        return run_trial(args, directory)


def run_trial(args: argparse.Namespace, directory: Path) -> dict[str, Any]:
    revision = command(["git", "rev-parse", "--verify", f"{args.revision}^{{commit}}"])
    docker = ["docker", "--host", "unix://" + os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
              + "/codebench-docker.sock"]
    worker, image = command([*docker, "inspect", "-f", "{{.Id}} {{.Config.Image}}",
                             "codebench-webserver-1"]).split()
    if image != f"codebench/app:{revision}":
        raise TrialError(f"Requested revision is not deployed: {image}")
    launch = args.run_id is None
    manifest_path = directory / "trial.json"
    prior = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else None
    run_id = str(UUID(args.run_id)) if args.run_id else prior["run_id"] if prior else str(uuid4())
    sources = [Path(__file__), HERE / "pattern_trial_worker.py", HERE / "pattern_trial_trace.py",
               *(ROOT / ".opencode" / "agents" / f"{name}.md" for name in ("judge", "tuner"))]
    checker = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in sources)).hexdigest()
    manifest = {"revision": revision, "run_id": run_id, "category": args.category, "launch": launch,
                "checker_digest": checker}
    if prior and prior != manifest:
        raise TrialError("Trial directory already belongs to a different experiment or rubric")
    if not prior:
        if launch:
            command([*docker, "exec", worker, "python", "-c",
                     "import os,sys; sys.exit(not all(os.getenv(k) for k in "
                     "('CODEBENCH_TRACE_PAYLOAD_DIR','MLFLOW_TRACKING_URI')))"])
        write(manifest_path, manifest)
    if launch:
        program = """
import sys
from dagster import DagsterRunStatus, RunsFilter
from codebench_pipeline.definitions import DEFAULT_HOME, build_definitions
from codebench_pipeline.runtime_instance import dataset_instance
category, run_id, revision = sys.argv[1:]
job = build_definitions(DEFAULT_HOME).resolve_job_def('capture_patterns')
with dataset_instance(DEFAULT_HOME) as instance:
    if instance.get_run_by_id(run_id) is not None:
        sys.exit(0)
    active = RunsFilter(statuses=[s for s in DagsterRunStatus if s not in
                         {DagsterRunStatus.SUCCESS,DagsterRunStatus.FAILURE,DagsterRunStatus.CANCELED}])
    for run in instance.get_runs(filters=active):
        if run.job_name == 'learn_rules' or (run.tags.get('dagster/partition') == category
                and run.job_name in {'capture_patterns','construct_rules'}):
            sys.exit('This rules partition is busy')
    job.execute_in_process(instance=instance, partition_key=category, run_id=run_id,
                           tags={'codebench/trial_revision':revision}, raise_on_error=False)
"""
        command([*docker, "exec", worker, "python", "-c", program, args.category, run_id, revision], timeout=3600)
    trace_cmd = [*docker, "exec", "codebench-mlflow-1", "python", "-c",
                 (HERE / "pattern_trial_trace.py").read_text(), run_id]
    deadline = time.monotonic() + args.trace_timeout
    while True:
        try:
            trace = json.loads(command(trace_cmd))
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise TrialError(f"Trace incomplete for {run_id}; resume with the same arguments") from None
            time.sleep(3)
    write(directory / "trace.json", trace)
    if trace["state"] != "OK":
        raise TrialError(f"Capture failed; see trace {trace['trace_id']}")
    read = [*docker, "exec", "-i", worker, "python", "-c", (HERE / "pattern_trial_worker.py").read_text()]
    data = json.loads(command(read, json.dumps({"run_id": run_id})))
    if data["category"] != args.category or (launch or data["revision_tag"]) and data["revision_tag"] != revision:
        raise ValueError("Run partition or revision does not match trial")
    batches = join_batches(data, trace)
    if {r["model"] for r in data["capture"]["runs"]} != {args.model}:
        raise TrialError("Capture requests do not match the fixed model")
    searches: list[dict[str, Any]] = []
    for batch in batches:
        number = batch["batch"]
        search = agent("judge", "search", {
            "batch": number, "rows": batch["rows"], "search_schema": data["search_schema"],
        }, Search, directory / f"search-{number}.json")
        if search.batch != number:
            raise ValueError("Judge searched the wrong batch")
        searches.append(search.model_dump())
    pages = json.loads(command(read, json.dumps({"run_id": run_id, "searches": searches})))
    candidates: list[dict[str, Any]] = []
    forms_by_batch: dict[int, list[BusinessForm]] = {}
    for batch in batches:
        number = batch["batch"]
        available = [*batch["rows"], *(r for page in pages[str(number)] for r in page["rows"])]
        unique = {r["id"]: r for r in available}
        refs = {f"r{i}": rid for i, rid in enumerate(unique, 1)}
        packet: dict[str, Any] = {
            "batch": number, "rows": [{**unique[rid], "id": ref} for ref, rid in refs.items()],
            "spec_schema": data["schema"],
            "constraints": "Use the supplied verifier schema and a bounded whole-command scope for allow. "
                           "A prefix contains a program and literal option selectors, never example operands. "
                           "A program name alone is not a bounded operation. For every witness, variant row "
                           "and contrast, copy only a supplied row ID (e.g. r1), never prose or a command.",
        }
        for attempt in range(1, 4):
            try:
                raw_path = directory / f"raw-discovery-{number}-{attempt}.json"
                reply = agent("judge", "discovery", packet, Discovery, raw_path)
                discovery = resolve_discovery(reply, number, refs)
                break
            except ValueError:
                packet["correction"] = "Return the exact schema. Use each supplied ID once per form, only in its proper group."
        else:
            raise TrialError(f"Invalid discovery evidence for batch {number} after three attempts")
        write(directory / f"discovery-{number}.json", discovery.model_dump())
        forms_by_batch[number] = discovery.forms
        candidates.extend({"batch": number, **p.model_dump()} for p in discovery.proposals)
    checks = json.loads(command(read, json.dumps({"run_id": run_id, "proposals": candidates})))["checks"]
    write(directory / "checks.json", checks)
    results: list[dict[str, Any]] = []
    requirements = data["capture"]["requirements"]
    catalog = {r["id"]: r["requirement_text"] for r in requirements}
    receipts = {r["id"]: r["receipt"] for r in requirements}
    for batch in batches:
        number = batch["batch"]
        own = [c for c in checks if c["batch"] == number]
        forms = forms_by_batch[number]
        review = agent("judge", "review", {**batch, "independent_checks": own, "category_requirements": catalog,
                       "forms": [f.model_dump() for f in forms], "search_pages": pages[str(number)]},
                       Review, directory / f"review-{number}.json")
        check_citation(batch, review.batch, review.span_id)
        ids = [r["id"] for r in batch["requirements"]]
        if set(review.unreadable_ids) - set(ids):
            raise ValueError("Judge cited an unknown requirement")
        misses = sorted({c["id"] for c in own if c["result"] == "missed"})
        coverage = [assess_form(form, linked, receipts)
                    for form, linked in zip(forms, review.form_requirement_ids, strict=True)]
        coverage_gap = any(f["status"] == "observed_gap" for f in coverage)
        results.append({
            **review.model_dump(), "patterns": len(ids), "confirmed_misses": misses,
            "form_coverage": coverage, "needs_more_patterns": not ids or bool(misses) or coverage_gap,
            "model_calls": sum(c["name"].startswith("LLM: ") for c in batch["calls"]),
            "tool_calls": sum(c["name"].startswith("Tool: ") for c in batch["calls"]),
            "independent_proposals": len(own),
            "passes": bool(ids) and not review.unreadable_ids and not misses and not coverage_gap,
        })
    proposal = agent("tuner", "experiment", {"batches": batches, "results": results}, Proposal,
                     directory / "proposal.json")
    if not 1 <= proposal.batch <= len(batches):
        raise ValueError("Tuner cited an unknown batch")
    check_citation(batches[proposal.batch - 1], proposal.batch, proposal.span_id)
    capture = data["capture"]
    batch_digest = hashlib.sha256(json.dumps([[r["id"] for r in b["rows"]] for b in batches]).encode()).hexdigest()
    report = {
        **manifest, "revision_verified_by_run": bool(data["revision_tag"]), "trace_id": trace["trace_id"],
        "train_digest": capture["train_digest"], "seeds": capture["seeds"], "guide": capture["guide_sha256"],
        "model": sorted({r["model"] for r in capture["runs"]}),
        "backend_revision": sorted({r["backend_revision"] for r in capture["runs"]}),
        "temperature": data["temperature"], "inference_digest": capture["inference_digest"],
        "batch_digest": batch_digest, "batches": results, "score": sum(r["passes"] for r in results) / len(results),
        "pass": all(r["passes"] for r in results), "proposal": proposal.model_dump(),
    }
    if args.incumbent:
        incumbent = json.loads(Path(args.incumbent).read_bytes())
        pins = ("checker_digest", "category", "model", "train_digest", "batch_digest", "seeds")
        if any(incumbent.get(key) != report[key] for key in pins):
            raise TrialError("Comparison requires identical rubric, Qwen model and pinned batches")
        report["score_delta"] = report["score"] - incumbent["score"]
        report["promote"] = bool(report["pass"] and report["revision_verified_by_run"] and report["score_delta"] > 0)
    write(directory / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--category", required=True, type=str)
    parser.add_argument("--model", default="qwen38-27b-fp8", help="Expected registered model, never a model override")
    parser.add_argument("--trial-dir", required=True)
    parser.add_argument("--run-id", help="Inspect a persisted run instead of materializing")
    parser.add_argument("--incumbent", help="Compare against a private report from the same frozen evaluation")
    parser.add_argument("--trace-timeout", type=int, default=90)
    arguments = parser.parse_args()
    if not re.fullmatch(r"CAT-[1-9]\d*", arguments.category):
        parser.error("Expected CAT-N")
    try:
        result = inspect(arguments)
    except TrialError as exc:
        print(f"Incomplete trial: {exc}", file=sys.stderr)
        sys.exit(2)
    except (ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        # Pydantic diagnostics and subprocess args can contain private trial data.
        print(f"Incomplete trial ({type(exc).__name__}). Run: {arguments.trial_dir}/trial.json", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(result))
    sys.exit(0 if result["pass"] else 1)
