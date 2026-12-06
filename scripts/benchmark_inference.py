"""Measure the Qwen serving knee using synthetic CodeBench-shaped requests."""

import argparse
import asyncio
import json
import math
import os
import random
import time
from dataclasses import dataclass

import httpx2

MODEL = "qwen4-35b-a3b-fp8"
WORDS = "alpha bronze cedar delta elm fern granite harbor iris jade kelp linen maple nickel olive".split()
WORKLOAD = {
    "discovery": (400, 512),
    "labeling": (2400, 8192),
    "rules": (7500, 4096),
}


@dataclass(frozen=True)
class Sample:
    workload: str
    seconds: float
    tokens: int


def request(index: int, workload: str) -> dict[str, object]:
    words, budget = WORKLOAD[workload]
    evidence = " ".join(random.Random(index).choices(WORDS, k=words))
    result = " ".join(random.Random(index + 42).choices(WORDS, k={"discovery": 30, "labeling": 80, "rules": 110}[workload]))
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Use the submit tool. Copy only the text inside RESULT tags into summary."},
            {"role": "user", "content": f"Case {index} evidence:\n{evidence}\n<RESULT>{result}</RESULT>"},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit a summary of the synthetic evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                    "additionalProperties": False,
                },
            },
        }],
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": False},
        "max_completion_tokens": budget,
        "temperature": 0,
        "stream": False,
    }


async def sample(client: httpx2.AsyncClient, index: int, workload: str) -> Sample:
    started = time.monotonic()
    response = await client.post("chat/completions", json=request(index, workload))
    response.raise_for_status()
    result = response.json()
    final = result["choices"][0]
    calls = final["message"]["tool_calls"]
    if final["finish_reason"] != "tool_calls" or not calls or not json.loads(
        calls[0]["function"]["arguments"]
    ).get("summary"):
        raise ValueError("Invalid synthetic completion")
    return Sample(workload, time.monotonic() - started, result["usage"]["completion_tokens"])


def p95(values: list[float]) -> float | None:
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 3) if values else None


async def measure(client: httpx2.AsyncClient, concurrency: int, requests: int, seed: int) -> dict[str, object]:
    jobs = list(enumerate(list(WORKLOAD) * requests, seed))
    random.Random(seed).shuffle(jobs)
    remaining = iter(jobs)
    results: list[Sample] = []
    errors: dict[str, int] = {}

    async def worker() -> None:
        for index, workload in remaining:
            try:
                results.append(await sample(client, index, workload))
            except httpx2.HTTPStatusError as error:
                name = f"HTTP {error.response.status_code}"
                errors[name] = errors.get(name, 0) + 1
            except (httpx2.HTTPError, ValueError, TypeError, IndexError, KeyError) as error:
                name = type(error).__name__
                errors[name] = errors.get(name, 0) + 1

    started = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.monotonic() - started
    return {
        "concurrency": concurrency,
        "completed": len(results),
        "errors": errors,
        "requests_per_second": round(len(results) / elapsed, 3),
        "output_tokens_per_second": round(sum(result.tokens for result in results) / elapsed, 2),
        "p95_seconds": {
            workload: p95([result.seconds for result in results if result.workload == workload])
            for workload in WORKLOAD
        },
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", nargs="+", required=True, type=int)
    parser.add_argument("--requests-per-workload", type=int, default=20)
    parser.add_argument("--seed", type=int, default=718)
    args = parser.parse_args()
    if min(*args.concurrency, args.requests_per_workload) < 1:
        parser.error("Request counts and concurrency must be positive")
    headers = {"X-CodeBench-Inference-Agent": "benchmark"}
    if key := os.environ.get("CODEBENCH_BENCHMARK_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    async with httpx2.AsyncClient(
        base_url=os.environ["CODEBENCH_BENCHMARK_URL"].rstrip("/") + "/",
        headers=headers, trust_env=False, timeout=120, follow_redirects=False,
        limits=httpx2.Limits(max_connections=max(args.concurrency)),
    ) as client:
        for index, workload in enumerate(WORKLOAD):
            try:
                await sample(client, args.seed - index - 1, workload)
            except (httpx2.HTTPError, ValueError, TypeError, IndexError, KeyError):
                raise SystemExit(f"Warm-up failed for {workload}; no sweep was run") from None
        for limit in args.concurrency:
            result = await measure(client, limit, args.requests_per_workload, args.seed + limit * 10000)
            print(json.dumps(result), flush=True)
            if result["errors"]:
                raise SystemExit("Stopped sweep after an error")


if __name__ == "__main__":
    asyncio.run(main())
