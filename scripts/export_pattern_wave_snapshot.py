"""Reconstruct local capture input from a pinned split CSV and exported trace seed batches."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from codebench_pipeline.rules_capture_facts import CaptureRow, comparison_command
from codebench_pipeline.rules_contracts import EvaluationInput, Labels, ModifyGold
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.rules_patterns import _seed_view as seed_view  # pyright: ignore[reportPrivateUsage]
from codebench_pipeline.train_tables import TRAIN_COLUMNS
from scripts.pattern_wave_trial import atomic


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--test-digest", required=True)
    p.add_argument("--trace", type=Path, action="append", required=True)
    p.add_argument("--parser", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    body = args.csv.read_bytes()
    if hashlib.sha256(body).hexdigest() != args.source_sha256:
        raise ValueError("CSV does not match the pinned source")
    csv.field_size_limit(32 << 20)
    records = csv.DictReader(io.StringIO(body.decode(), newline=""))
    if records.fieldnames != list(TRAIN_COLUMNS):
        raise ValueError("Unexpected source schema")
    # Keep the merge's stable category ordering.
    raw = sorted(records, key=lambda row: row["category"].split()[0])
    pin = subprocess.check_output([args.parser, "-version"], text=True).strip()
    server = subprocess.Popen([args.parser, "-listen", "127.0.0.1:0"], stdout=subprocess.PIPE, text=True)
    rows: list[dict[str, Any]] = []
    try:
        assert server.stdout is not None
        client = BashguardClient("http://" + server.stdout.readline().strip(), pin)
        inputs = [EvaluationInput(id=f"test:{args.test_digest}:{i}", command=r["command"]) for i, r in enumerate(raw)]
        for start in range(0, len(inputs), 4):
            batch = tuple(inputs[start:start + 4])
            for inp, analysis, rec in zip(batch, client.analyze(batch), raw[start:start + 4], strict=True):
                label_type = ModifyGold if rec["class"].strip().lower() == "modify" else Labels
                decision = label_type.model_validate({"category": rec["category"].split()[0], "risk": rec["risk"].split()[0],
                                                  "action": rec["class"].strip().lower(),
                                                  "severity": rec["severity"].strip().lower()})
                command = comparison_command(inp.id, inp.command, analysis.analysis).masked_command
                witness = CaptureRow(id=inp.id, gold=decision, masked_command=command)
                rows.append(seed_view(witness, analysis.analysis, 1).model_dump(mode="json", exclude={"number"}))
    finally:
        server.terminate()
        server.wait()
    by_id = {r["id"]: r for r in rows}
    batches: dict[str, list[str]] = {}
    for path in args.trace:
        trace = json.loads(path.read_bytes())
        if trace["state"] != "OK":
            raise ValueError("Incomplete trace")
        for number, item in trace["batches"].items():
            members = item["rows"]
            key = members[0]["gold"]["category"] + "/" + number
            if key in batches:
                raise ValueError("Duplicate batch")
            batches[key] = [r["id"] for r in members]
            for r in members:
                if by_id.get(r["id"]) != {k: v for k, v in r.items() if k != "number"}:
                    raise ValueError("Reconstructed input differs from exported seed witness")
    atomic(args.out, json.dumps({"split": "test", "test_digest": args.test_digest,
                                 "source_sha256": args.source_sha256, "rows": rows, "batches": batches}).encode())
    print(f"Verified {sum(map(len, batches.values()))} seed witnesses across {len(batches)} batches; {len(rows)} test rows")


if __name__ == "__main__":
    main()
