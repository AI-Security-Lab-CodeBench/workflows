# Shared inference

Production Compose runs one LiteLLM process serving `qwen4-35b-a3b-fp8`.
The backend serves Qwen4-35B-A3B-FP8 in text-only mode with vLLM tensor
parallelism across two H100s. Webserver and daemon use `http://litellm:4000/v1`.
Host clients use `http://<docker-host>:4000/v1` and the scoped inference key.
`GET /v1/models` uses the same bearer key and lists the configured client
model IDs without contacting the upstream.
Labeling, discovery, rules, synthetic pilot subprocesses and
evaluation use the same Qwen pool. The gateway rejects other models,
request-level credentials and URL overrides. It serves nonstreaming Chat
Completions. Workers with the gateway configured cannot launch native inference.
Tool execution and grounding remain in the callers.

LiteLLM's native per-deployment limit remains a hard backstop. An extension in
the same process admits up to that limit and waits asynchronously during
contention. It dispatches round-robin between agent roles and FIFO within
each role. An agent can use all slots when alone. A slot belongs to a single
request, including if its caller disconnects during generation. Excess
pending work beyond the configured per-role bound returns `503`; exceeding
the queue deadline returns `504`.
Keep one proxy worker and replica; starting additional replicas multiplies
the physical concurrency limit.

For Qwen calls with a required or named function, `finish_reason: length`
means the tool arguments may be incomplete even if the upstream returned
HTTP 200. The proxy discards that completion and readmits the original
request once, with the same tool schema and token budget. The retry uses
the normal shared queue and counts against `CODEBENCH_QWEN_MAX_RETRIES`.
The same one-retry limit applies if a required call is missing or its
arguments do not match the offered function's JSON schema. For that retry
only, the gateway requests strict function arguments from vLLM; successful
first attempts do not pay for constrained decoding. Validation uses local
schema definitions and does not fetch remote references. If no retry
remains or the retry also returns an invalid or truncated call, the client gets HTTP 422.
Text and automatic-tool requests keep their original finish reasons.

Qwen requests that supply both `reasoning_effort` and `thinking_token_budget`
use bounded inference. The gateway accepts `medium` (up to 1,536 thinking
tokens) and `high` (up to 4,096). Both use Qwen4's native `high` template;
the application levels differ by their hard thinking caps. The request must
reserve more completion tokens than thinking tokens and use strict JSON
or a single strictly constrained tool call. An explicit XGrammar tag bounds
whitespace and constrains Qwen's native tool envelope or structured JSON.
The gateway tokenizes the upstream formatting before generation, rejects
an over-context request, then checks the reported prompt count and separate
generation caps. Bounded requests make a single attempt.

The proxy scrapes the Qwen scheduler every 250 ms, plus scrape time. It
pauses new Qwen work when the backend has any waiting requests, used KV
blocks reach the configured threshold (50% by default), or its metrics are
missing, invalid, or more than two seconds old. Waiting requests keep
their normal queue deadline. Active generations continue. The
proxy resumes admission automatically on healthy telemetry. It returns
`503` from readiness during a pause; Compose checks liveness separately.
If vLLM emits a different `model_name` on its scheduler gauges, set
`CODEBENCH_QWEN_METRICS_MODEL` in the gateway's private environment to that
exact label. This setting only selects metrics; requests still use
`qwen4-35b-a3b-fp8`.

Qwen batches use concurrent Chat Completions so the serving engine can
batch independent generations and return results as they finish. The
local slot count bounds gateway concurrency; live telemetry gates slot
refills separately. If the upstream is reachable directly, only upstream
authentication or a network rule can prevent external clients bypassing
the gateway.

## Benchmark and operate

Run `scripts/benchmark_inference.py` from a container that can reach the model.
Set `CODEBENCH_BENCHMARK_URL` and, if required, `CODEBENCH_BENCHMARK_API_KEY` in
its private environment. First measure the backend during a quiet window,
then repeat against LiteLLM at the candidate cap. Use `--concurrency` to sweep
limits and `--requests-per-workload` for repetitions. The script uses synthetic
prompts and tool calls and emits throughput, failures and per-workload p95
latency. Change the seed for a second trial. Judge any latency increase against
the absolute cost for the workload, as well as against its baseline.

The following baseline measurements are for the former Qwen3.8 server. In the 60-request-per-setting
recheck, concurrency **2** raised throughput from **0.847 to 1.426 req/s**
and **87.47 to 148.02 output tok/s**. Its p95 costs were +0.281 s for
discovery, +0.359 s for labeling and +0.328 s for rules. At concurrency 3,
throughput rose to 1.854 req/s, but labeling and rules p95 were each more
than 0.65 s above baseline. A wider sweep reached 3.663 req/s at 16, with
5.511 s rules p95; hardware saturation was not established.

Through the deployed proxy, 36 requests per setting completed without error.
One client reached 0.912 req/s; two reached 1.670 req/s (173.68 output tok/s),
with p95 increases of 0.101 s, 0.151 s and 0.209 s across the three workloads.
Four clients sharing two slots completed without `429`; queueing raised p95
to 3.063 s, 3.083 s and 4.051 s. This was the initial latency-oriented setting.

For batch throughput, the direct backend completed 144 requests at each of
eight and 16 concurrent clients, without errors. Throughput rose from
3.182 to **7.215 req/s** (329.54 to **747.24 output tok/s**). At 16, peak KV
usage was 5.70%, with one sample reporting a single waiting request. The
24-client trial hit the scheduler queue stop threshold and was discontinued.
The Qwen3.8 batch deployment used **16 shared Qwen slots**. CAT-3 can run up to
**32 rows** in a labeling packet so it can fill generation slots while
other rows are grounding. Grounding still has its own organization quota.
The live gateway delivered **7.401 req/s** (768.04 output tok/s) with 16
clients. With 32 clients it completed all 144 requests at **7.301 req/s**;
the backend still peaked at 16 running requests, with no scheduler queue
observed and 5.48% peak KV usage.

### Qwen4 slot selection on the agent workloads

The Qwen4 deployment uses **16 shared slots**. With 32 submitting clients,
replay of recorded labeler and rules requests gave the following valid
completions per second. Counts include the time spent on internal retries.
Each cell covers two batches totaling 192 requests; both caps received the
same inputs, in opposite first-replay order across the two batches.

| Workload | 16 slots | 32 slots |
| --- | ---: | ---: |
| Labeler only | 2.79 | 2.80 |
| Rules only | 6.24 | 3.43 |
| Equal mix | 3.54 | 3.54 |

All 1,152 calls in that comparison satisfied their tool schemas. In a
second, three-way comparison, each cap saw the same 288 mixed requests.
Rotating first, second and third replay order gave **3.34, 3.33 and 3.35
valid requests/s** at 16, 24 and 32 slots. Peak scheduler waiting counts
were 10, 16 and 24. Each cap returned one explicit 422 in the same rules
cohort. Higher caps gave no meaningful mixed-throughput gain.

These are **model calls**, not labels or finished rules per second. The
replay preserves the recorded conversation, offered tools, sampling settings
and output budget; it checks returned arguments without executing tools.
The times depend on prompt mix and cache state. A previously unreplayed
96-call mixed batch at the selected cap passed 96/96 at 1.65 requests/s.

Use the private `.env.litellm` template for settings. Never put the
upstream URL or master key in the worker environment. Luna remains
available in the separate synthetic test configuration.

Before changing the cap or replacing the proxy, drain pipeline work and
check backend metrics for zero running and queued generations. Use
`docker compose up --no-deps --wait litellm` from the published release and
private deployment environment. Do not start a parallel production proxy.
The shared-stack E2E runner disables the deployed inference route for its
synthetic runs. To test the actual proxy and queue with a local synthetic
upstream, run the proxy image with `--network none --entrypoint python`
and `/opt/codebench-litellm/test_proxy.py`.

The proxy writes `qwen-inflight` on its persistent volume before dispatching
Qwen work and removes it once all admitted calls have confirmed terminal
responses. After an uncertain response, the same proxy stops dispatching
Qwen requests and waits for its admitted calls to exit. It clears the fence
only after five seconds of fresh, idle scheduler telemetry. Missing, stale,
busy, or pressured telemetry restarts that interval. Pending work stays in
the bounded admission queue. The proxy retries a nonstreaming Qwen `502`
up to `CODEBENCH_QWEN_MAX_RETRIES` times (default `3`, range `0`–`3`).
Backoff starts at `CODEBENCH_QWEN_RETRY_BASE_SECONDS` (default `5`, range
`1`–`10`) and doubles each time: 5, 10, and 20 seconds by default. Backoff
holds no inference slot. Each retry waits for the scheduler drain as well,
and the final `502` is returned if it exhausts the retry budget. The proxy
logs only the upstream exception class and status.

An inherited marker keeps Qwen fenced across process replacement. To recover
that case, confirm from the Qwen server that the previous proxy can no longer
submit and the scheduler has drained, remove the marker from the gateway
volume, then restart the proxy. Readiness reports `503` while Qwen is fenced.
