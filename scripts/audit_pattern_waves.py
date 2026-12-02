"""Blindly screen every visible train row against frozen prose, including regex nonmatches."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import Field

from codebench_pipeline.pattern_waves import Generate, Hypothesis, Repair, Review, Snapshot, Wave, ask
from codebench_pipeline.typed_config import ConfigArtifact
from scripts.pattern_wave_trial import LocalText, atomic, capture, passages


class Judgments(ConfigArtifact):
    claims: dict[str, Review] = Field(description="One independent review for each supplied claim ID.")


type Document = dict[str, Any]


def audit(snapshot: Snapshot, report: Document, judge: Generate, *, workers: int, chunk: int,
          rescue: bool = False, order_seed: str = "") -> Document:
    if workers < 1 or chunk < 1:
        raise ValueError("Positive audit budgets required")
    if report["summary"]["train_digest"] != snapshot.train_digest:
        raise ValueError("Train digest mismatch")
    eligible = {"supported", "seed_only"} if rescue else {"supported"}
    candidates = {f"{batch}:{i}": record for batch, records in report["results"].items()
                  for i, record in enumerate(records) if record["status"] in eligible}
    wave = Wave(snapshot, judge, judge, passages)
    visible = sorted((i for i, row in enumerate(snapshot.rows) if row.masked_command),
                     key=lambda i: hashlib.sha256((order_seed + snapshot.rows[i].id).encode()).digest())
    # Opaque keys do not expose batch/category membership or the proposed decision.
    keys = {str(n): k for n, k in enumerate(candidates, 1)}
    grouped = [visible[n:n + chunk] for n in range(0, len(visible), chunk)]

    def screen(task: tuple[list[int], dict[str, str]]) -> Judgments:
        ids, subset = task
        result = ask("audit", "Screen every row independently against EACH natural-language claim. Identify "
                     "the intended operation and its explicit preconditions, even if implemented with different "
                     "syntax. Ignore decision words in the claim; you do not know the reviewed labels. Do not "
                     "infer runtime behavior from incidental mentions. List row numbers that are in scope, "
                     "and uncertain rows when the observed command is genuinely ambiguous about the claimed "
                     "operation. All others are out of scope. Use the supplied row numbers, never array offsets.",
                     {"claims": {n: candidates[k]["claim"] for n, k in subset.items()},
                      "rows": [wave.view(i, labels=False) for i in ids]}, Judgments, judge)
        if set(result.claims) != set(subset):
            raise ValueError("Incomplete independent claim screen")
        for r in result.claims.values():
            yes, unknown = set(r.in_scope), set(r.uncertain)
            if not (yes | unknown) <= set(ids) or yes & unknown:
                raise ValueError("Invalid blind audit row reference")
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        names = list(keys.items())
        tasks = [(ids, dict(names[i:i + 4])) for i in range(0, len(names), 4) for ids in grouped]
        reviews = list(pool.map(screen, tasks))
    result: dict[str, Document] = {}
    for n, key in keys.items():
        record = candidates[key]
        final = record["history"][-1]
        readings = [r.claims[n] for r in reviews if n in r.claims]
        semantics = {i for reading in readings for i in reading.in_scope}
        unknown = {i for reading in readings for i in reading.uncertain}
        positive = {i for i in semantics if snapshot.rows[i].gold.model_dump() == record["decision"]}
        conflicts = semantics - positive
        specific: set[int] = set(final["check"]["specific_ids"])
        hypothesis = Hypothesis.model_validate_json(json.dumps(final["hypothesis"]))
        cited, contrast = set(hypothesis.seeds), hypothesis.contrast
        batch, _ = key.rsplit(":", 1)
        batch_ids = {int(r.rsplit(":", 1)[1]) for r in snapshot.batches[batch]}
        batch_text = {snapshot.rows[i].masked_command for i in batch_ids}
        fresh = {i for i in positive - batch_ids if snapshot.rows[i].masked_command not in batch_text}
        meaningful = all(reading.meaningful for reading in readings if reading.in_scope)
        # The independent claim screen supersedes imperfect retrieval. Regex precision and
        # missed forms are reported separately and never define the downstream requirement.
        tested_contrast = (contrast is not None and contrast in visible and contrast not in semantics
                           and contrast not in unknown and snapshot.rows[contrast].gold.model_dump() != record["decision"])
        supported = meaningful and not conflicts and cited <= positive and bool(fresh) and tested_contrast
        result[key] = {"supported_on_known_rows": supported, "semantic_support": sorted(positive),
                       "new_semantic_support": sorted(fresh), "meaningful": meaningful,
                       "conflict_ids": sorted(conflicts), "probe_missed": sorted(positive - specific),
                       "probe_overmatched": sorted(specific - positive), "uncertain": sorted(unknown)}
    return {"train_digest": snapshot.train_digest, "visible": len(visible), "unsearchable": len(snapshot.rows)-len(visible),
            "claims": result, "screens": [r.model_dump() for r in reviews]}


def requirements(snapshot: Snapshot, report: Document, measured: Document) -> list[Document]:
    retained: list[Document] = []
    for key, verdict in measured["claims"].items():
        if not verdict["supported_on_known_rows"]:
            continue
        batch, index = key.rsplit(":", 1)
        record = report["results"][batch][int(index)]
        h = Hypothesis.model_validate_json(json.dumps(record["history"][-1]["hypothesis"]))
        if h.contrast is None:
            raise ValueError("Verified handoff requires a checked contrast")
        contrast_id = snapshot.rows[h.contrast].id
        def ids(numbers: list[int]) -> list[str]:
            return [snapshot.rows[i].id for i in numbers]
        retained.append({"claim": record["claim"], "decision": record["decision"], "batch": batch,
                         "candidate": key, "train_digest": snapshot.train_digest, "seeds": ids(list(h.seeds)),
                         "capture_report_sha256": measured["report_sha256"], "judge": measured["judge"],
                         "contrast": contrast_id, "support": ids(verdict["semantic_support"]),
                         "uncertain": ids(verdict["uncertain"]), "unsearchable": measured["unsearchable"],
                         "scope": "known_visible_train_only"})
    return retained


def attach_examples(snapshot: Snapshot, retained: list[Document]) -> list[Document]:
    """Resolve train IDs after confirmation, so disputed positives cannot become examples."""
    indexed = {row.id: row for row in snapshot.rows}
    for requirement in retained:
        support = set(requirement["support"])
        ids = dict.fromkeys([*requirement["seeds"], *requirement["support"]])
        candidates = [rid for rid in ids if rid in support]
        selected: list[str] = []
        seen_shapes: set[str] = set()
        for rid in candidates:
            row = indexed[rid]
            shape = json.dumps([row.calls, row.direct_pipe], sort_keys=True)
            if shape not in seen_shapes:
                selected.append(rid)
                seen_shapes.add(shape)
            if len(selected) == 3:
                break
        remaining = [rid for rid in candidates if rid not in selected]
        selected.extend(remaining[:3 - len(selected)])
        requirement["examples"] = [indexed[rid].model_dump(mode="json") for rid in selected]
        requirement["contrast_example"] = indexed[requirement["contrast"]].model_dump(mode="json")
    return retained


def refine(snapshot: Snapshot, report: Document, verdicts: Document, wave: Wave, workers: int) -> Document:
    """Return a separate frozen trial generation; never overwrite a failed claim or its evidence."""
    jobs: list[tuple[str, Document, Document, str]] = []
    for key, verdict in verdicts["claims"].items():
        if not verdict["supported_on_known_rows"]:
            batch, index = key.rsplit(":", 1)
            jobs.append((batch, report["results"][batch][int(index)], verdict, key))

    def repair(job: tuple[str, Document, Document, str]) -> tuple[str, Document]:
        batch, record, verdict, key = job
        seeds = {int(r.rsplit(":", 1)[1]) for r in snapshot.batches[batch]}
        evidence = {k: [wave.view(i) for i in verdict[k][:5]] for k in [
            "semantic_support", "conflict_ids", "probe_missed", "probe_overmatched", "uncertain"]}
        h = record["history"][-1]["hypothesis"]
        revised = ask("revise_scope", "Independent examination of the entire visible train found these examples. "
                      "Decide whether an observable distinction explains the different decisions. Revise the "
                      "plain-language operation if justified, or abstain. Do not patch by naming a file, "
                      "source, or incidental spelling. Preserve the target decision and cite original seeds only.",
                      {"hypothesis": h, "decision": record["decision"], "evidence": evidence,
                       "seeds": [wave.view(i) for i in sorted(seeds)]}, Repair, wave.generate).hypothesis
        if revised is None:
            return batch, {"status": "abstained", "parent": key}
        try:
            wave.check_ids(revised, seeds)
        except ValueError as exc:
            return batch, {"status": "invalid_revision", "parent": key, "reason": str(exc)}
        if snapshot.rows[revised.seeds[0]].gold.model_dump() != record["decision"]:
            return batch, {"status": "changed_target", "parent": key}
        candidate = wave.pattern(revised, seeds, 2)
        return batch, {**candidate, "parent": key}

    results: dict[str, list[Document]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch, output in pool.map(repair, jobs):
            results.setdefault(batch, []).append(output)
    return {"summary": {**report["summary"], "phase": "semantic_repair"}, "results": results}


def confirm(data: Snapshot, generations: list[tuple[Document, Document]], out: Path, judge: Generate,
            workers: int, chunk: int, order_seed: str, judge_model: str) -> list[Document]:
    """Freeze first-screen passes. Only agree-on-support rows survive a second presentation."""
    records: dict[str, list[Document]] = {}
    prior: dict[str, Document] = {}
    for report, measured in generations:
        for req in requirements(data, report, measured):
            batch, index = req["candidate"].rsplit(":", 1)
            items = records.setdefault(batch, [])
            prior[f"{batch}:{len(items)}"] = {**req, "generation": report["summary"].get("phase", "discovery")}
            items.append(report["results"][batch][int(index)])
    frozen = {"summary": generations[0][0]["summary"], "results": records, "first_screen": prior}
    payload = json.dumps(frozen).encode()
    atomic(out / "frozen.json", payload)
    repeat = audit(data, frozen, judge, workers=workers, chunk=chunk, rescue=True, order_seed=order_seed)
    repeat.update(judge=judge_model, order_seed=order_seed, report_sha256=hashlib.sha256(payload).hexdigest())
    atomic(out / "confirmation.json", json.dumps(repeat).encode())
    retained: list[Document] = []
    for req in requirements(data, frozen, repeat):
        baseline = prior[req["candidate"]]
        left, right = set(baseline["support"]), set(req["support"])
        common: set[str] = left & right
        batch_rows = set(data.batches[req["batch"]])
        seen = {r.masked_command for r in data.rows if r.id in batch_rows}
        nonseed = common - batch_rows
        if not any(r.id in nonseed and r.masked_command not in seen for r in data.rows):
            continue
        unresolved = set(req["uncertain"]) | set(baseline["uncertain"]) | (left ^ right)
        retained.append({**req, "support": sorted(common), "uncertain": sorted(unresolved),
                         "generation": baseline["generation"],
                         "first_screen_report_sha256": baseline["capture_report_sha256"]})
    return retained


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path)
    source.add_argument("--batch", action="append", help="Discover and verify this exported batch in one trial.")
    p.add_argument("--model")
    p.add_argument("--variant", default="low")
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--judge-variant", default="low")
    p.add_argument("--order-seed", default="")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--rescue-seed-only", action=argparse.BooleanOptionalAction, default=True,
                   help="Audit anchored prose even if its regex found no fresh support (default: enabled).")
    p.add_argument("--confirm", action="store_true", help="Require a second full screen and intersect its support.")
    p.add_argument("--repair", action="store_true", help="Run one independent revision wave and re-audit frozen repairs.")
    a = p.parse_args()
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    snapshot_bytes = a.snapshot.read_bytes()
    report_path = a.report
    if a.batch:
        if not a.model:
            p.error("--batch requires --model")
        report_path = capture(a.snapshot, a.out / "capture", a.batch, a.model, a.judge_model,
                              a.variant, a.workers, a.attempts)
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if hashlib.sha256(snapshot_bytes).hexdigest() != report["summary"]["snapshot_sha256"]:
        raise ValueError("Local snapshot does not match trial")
    data = Snapshot.model_validate_json(snapshot_bytes)
    judge = LocalText(a.out, a.judge_model, a.judge_variant)
    result = audit(data, report, judge, workers=a.workers, chunk=a.chunk, rescue=a.rescue_seed_only,
                   order_seed=a.order_seed)
    result.update(judge=a.judge_model, judge_variant=a.judge_variant, order_seed=a.order_seed,
                  report_sha256=hashlib.sha256(report_bytes).hexdigest())
    atomic(a.out / "audit.json", json.dumps(result).encode())
    retained = requirements(data, report, result)
    generations = [(report, result)]
    print(json.dumps({k: {"passes": v["supported_on_known_rows"], "support": len(v["semantic_support"]),
                          "conflicts": len(v["conflict_ids"]), "unknown": len(v["uncertain"])}
                      for k, v in result["claims"].items()}))
    if a.repair:
        model = LocalText(a.out, report["summary"]["model"], report["summary"]["variant"])
        repaired = refine(data, report, result, Wave(data, model, judge, passages), a.workers)
        atomic(a.out / "repaired.json", json.dumps(repaired).encode())
        if any(r["status"] in {"seed_only", "supported"} for batch in repaired["results"].values() for r in batch):
            final = audit(data, repaired, judge, workers=a.workers, chunk=a.chunk, rescue=True, order_seed=a.order_seed)
            final.update(judge=a.judge_model, judge_variant=a.judge_variant, order_seed=a.order_seed,
                         report_sha256=hashlib.sha256((a.out / "repaired.json").read_bytes()).hexdigest())
            atomic(a.out / "repaired-audit.json", json.dumps(final).encode())
            retained.extend({**r, "generation": "semantic_repair"} for r in requirements(data, repaired, final))
            generations.append((repaired, final))
            print("Repairs:", {k: (v["supported_on_known_rows"], len(v["semantic_support"]), len(v["conflict_ids"]))
                               for k, v in final["claims"].items()})
    if a.confirm:
        retained = confirm(data, generations, a.out, LocalText(a.out, a.judge_model, "medium"), a.workers,
                           a.chunk, a.order_seed + ":confirmation", a.judge_model)
    atomic(a.out / "requirements.json", json.dumps(attach_examples(data, retained)).encode())
    print(f"Retained {len(retained)} prose requirements on known visible train.")


if __name__ == "__main__":
    main()
