"""Replay pattern discovery against an exported train snapshot, without Dagster or shared inference."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from codebench_pipeline.pattern_waves import Snapshot, Wave
from codebench_pipeline.rules_pattern_grounding import PUBLIC_MANUALS
from codebench_pipeline.rules_pattern_grounding import _passages as manual_passages  # pyright: ignore[reportPrivateUsage]


@lru_cache(maxsize=256)
def passages(program: str, flags: tuple[str, ...]) -> tuple[str, ...]:
    if program not in PUBLIC_MANUALS:
        return ()
    try:
        manual = subprocess.run(["man", "-P", "cat", "--", program], capture_output=True, timeout=4,
                                env={**os.environ, "MANWIDTH": "100", "MAN_KEEP_FORMATTING": ""})
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ()
    if manual.returncode:
        return ()
    return manual_passages(manual.stdout.decode(errors="replace"), flags)


def atomic(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(payload)
        name = handle.name
    os.replace(name, path)


class LocalText:
    """Stateless text generation only. No agent, tool execution, shared Qwen gateway or worker."""

    def __init__(self, directory: Path, model: str, variant: str):
        self.directory = directory
        self.model = model
        self.variant = variant
        self.calls: Counter[str] = Counter()
        self.lock = Lock()
        self.base = subprocess.check_output(["opencode", "service", "status"], text=True).strip()
        if urlsplit(self.base).hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("Expected the local inference client")
        credential = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "opencode/service-prod.json"
        password = json.loads(credential.read_bytes())["password"]
        self.auth = "Basic " + base64.b64encode(f"opencode:{password}".encode()).decode()

    def __call__(self, kind: str, prompt: str) -> str:
        provider, model = self.model.split("/", 1)
        request = {"model": {"providerID": provider, "id": model, "variant": self.variant}, "prompt": prompt}
        body = json.dumps(request).encode()
        digest = hashlib.sha256(body).hexdigest()
        path = self.directory / f"{kind}-{digest}.json"
        with self.lock:
            self.calls[kind] += 1
        if path.exists():
            return json.loads(path.read_bytes())["text"]
        req = urllib.request.Request(self.base + "/api/experimental/generate/text", body,
                                     {"Content-Type": "application/json", "Authorization": self.auth})
        with urllib.request.urlopen(req, timeout=180) as response:
            text = json.load(response)["data"]["text"]
        atomic(path, json.dumps({"request": request, "text": text}).encode())
        return text


def capture(snapshot: Path, out: Path, batches: list[str], model: str, judge_model: str,
            variant: str, workers: int, attempts: int) -> Path:
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    snapshot_bytes = snapshot.read_bytes()
    data = Snapshot.model_validate_json(snapshot_bytes)
    generate = LocalText(out, model, variant)
    judge = LocalText(out, judge_model, variant)
    started = time.monotonic()
    results = Wave(data, generate, judge, passages).run(batches, workers=workers, attempts=attempts)
    counts = Counter(str(r["status"]) for rows in results.values() for r in rows)
    summary = {"train_rows": len(data.rows), "train_digest": data.train_digest,
               "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(), "batches": batches,
               "model": model, "judge_model": judge_model, "variant": variant,
               "workers": workers, "attempts": attempts, "seconds": round(time.monotonic() - started, 2),
               "statuses": counts, "logical_calls": dict(generate.calls + judge.calls)}
    path = out / "report.json"
    atomic(path, json.dumps({"summary": summary, "results": results}).encode())
    print(json.dumps(summary))
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", action="append", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--variant", default="low")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--attempts", type=int, default=2)
    a = p.parse_args()
    os.umask(0o077)
    capture(a.snapshot, a.out, a.batch, a.model, a.judge_model, a.variant, a.workers, a.attempts)


if __name__ == "__main__":
    main()
