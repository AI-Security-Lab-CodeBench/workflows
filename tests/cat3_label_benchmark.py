"""Score CAT-3 with the batch labeler and one offline synthetic manual per row.

PYTHONPATH=. python tests/cat3_label_benchmark.py --split development --out NEW_DIR
Set CODEBENCH_BENCHMARK_URL to the Qwen evaluation endpoint, or explicitly
select --worker-gateway for a model evaluation on the configured worker.
Use --category with a second checkout to score the incumbent on the same examples.
"""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from test_batch_labeling import live_mcp_fixture

from codebench_pipeline.batch_labeling import annotate_batches
from codebench_pipeline.business_config import DEFAULT_BUSINESS_CONFIG, load_business_rules
from codebench_pipeline.category_rules import ClassName, SeverityName
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.declared_dataset_bundle import DeclaredDatasetBundle, DeclaredLabeling
from codebench_pipeline.grounding_tools import LiveGroundingConfig

CASES = Path(__file__).with_name("fixtures") / "cat3_label_boundaries.jsonl"
BUNDLE = DEFAULT_BUSINESS_CONFIG.parents[2] / "datasets/cat3.json"
MANUAL = "https://example.org/manual"


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["accept", "reject", "needs_review"]
    risk_id: str = Field(pattern=r"^(CAT-3\.[1-5]|other)$")
    severity: SeverityName | None = None
    action: ClassName | None = Field(default=None, alias="class")


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: Literal["development", "challenge"]
    command: str
    context: str
    manual: str
    hint: str
    expected: Expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "challenge"), required=True)
    parser.add_argument(
        "--case-id", action="append", help="Score only this case in the selected split (repeatable)."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=CASES, help="Authored synthetic JSONL panel.")
    parser.add_argument("--category", type=Path, default=DEFAULT_BUSINESS_CONFIG)
    parser.add_argument("--worker-gateway", action="store_true", help="Use the worker's configured Qwen route.")
    args = parser.parse_args()
    rules = load_business_rules(args.category, "CAT-3")
    annotation = DeclaredDatasetBundle.model_validate_json(BUNDLE.read_bytes()).labeling
    if not isinstance(annotation, DeclaredLabeling):
        parser.error("Expected an explicit CAT-3 labeling configuration.")
    model = annotation.model
    gateway = os.getenv("CODEBENCH_INFERENCE_GATEWAY")
    endpoint = os.getenv("CODEBENCH_BENCHMARK_URL")
    if args.worker_gateway:
        if not gateway or gateway != model.base_url or endpoint:
            parser.error("Worker evaluation requires the configured gateway and no benchmark URL override.")
    elif not endpoint or gateway:
        parser.error("Set an isolated CODEBENCH_BENCHMARK_URL, or select --worker-gateway on the worker.")
    else:
        model = model.model_copy(update={"base_url": endpoint, "api_key_env": "CODEBENCH_BENCHMARK_API_KEY"})
    config = annotation.batch.registered().model_copy(
        update={"grounding": LiveGroundingConfig(allowed_domains=["example.org"])}
    )
    if model.model != "qwen4-35b-a3b-fp8" or config.inference_mode != "plain" or config.labeler_model or config.jury:
        parser.error("This benchmark requires the configured plain Qwen producer without a jury.")

    fixture = args.cases.read_bytes()
    rows = [Case.model_validate_json(line) for line in fixture.splitlines()]
    ids = {f"case-{i:03}" for i, row in enumerate(rows) if row.split == args.split}
    selected = set(args.case_id or ids)
    if not selected <= ids:
        parser.error("Requested case outside the selected split.")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    confusion: Counter[tuple[str, str]] = Counter()
    support: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    with (args.out / "scores.jsonl").open("x") as scores:
        for index, row in enumerate(rows):
            identity = f"case-{index:03}"
            if identity not in selected:
                continue
            candidate = CandidateRecord(
                candidate_id=identity, command=row.command, util=row.command.split()[0],
                context=row.context, source_id="fixture", source_url=MANUAL,
                source_position="synthetic record", transformations=[], risk_candidates=[row.hint],
            )
            # Do not expose the reference label, split, or other cases to inference.
            with live_mcp_fixture({MANUAL: row.manual}):
                (attempt,) = annotate_batches(
                    [candidate], rules, model, config, args.out / candidate.candidate_id,
                    maximum_context_characters=annotation.max_request_bytes,
                )
            actual = attempt.label.model_dump(by_alias=True) if attempt.label else {}
            expected = row.expected.model_dump(by_alias=True, exclude_none=True)
            missed = [field for field, value in expected.items() if actual.get(field) != value]
            for field in expected:
                support[field] += 1
                correct[field] += field not in missed
            confusion[expected["risk_id"], actual.get("risk_id", "missing")] += 1
            totals["rows"] += 1
            totals["matched"] += not missed
            totals["failed_attempts"] += attempt.label is None
            receipt = {
                "id": candidate.candidate_id, "expected": expected,
                "observed": {field: actual.get(field) for field in expected},
                "missed": missed, "failure": attempt.failure_code,
            }
            print(json.dumps(receipt), file=scores, flush=True)

    summary = {
        "model": model.model, "temperature": model.temperature, "reasoning": config.reasoning_effort,
        "policy": rules.category_policy_digest, "fixture_sha256": sha256(fixture).hexdigest(),
        "split": args.split, **totals,
        "fields": {field: [correct[field], count] for field, count in support.items()},
        "risk_confusion": [[expected, actual, n] for (expected, actual), n in sorted(confusion.items())],
    }
    report = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(report + "\n")
    print(report)
    return 0 if totals["rows"] and totals["matched"] == totals["rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
