# Shared inference

Compose runs one LiteLLM process with one deployment each for
`qwen38-27b-fp8` and `gpt-6-luna`. Webserver and daemon use
`http://litellm:4000/v1`, including when a stored configuration has an older
endpoint. Labeling, discovery, rules, synthetic pilot subprocesses and
evaluation use the same gateway. It serves nonstreaming Chat Completions
and Luna Responses; it rejects request-level credentials and URL overrides.
Tool execution and grounding remain in the callers.

LiteLLM's native per-deployment limit remains a hard backstop. An extension in
the same process admits up to that limit and waits asynchronously during
contention. It dispatches round-robin between agent roles and FIFO within
each role. An agent can use all slots when alone. A slot belongs to a single
request, including if its caller disconnects during generation. Excess
pending work beyond the configured per-role bound returns `503`; exceeding
the queue deadline returns `504`. Qwen and Luna have separate capacity.
Keep one proxy worker and replica; starting additional replicas multiplies
the physical concurrency limit.

## Benchmark and operate

Run `scripts/benchmark_inference.py` from a container that can reach the model.
Set `CODEBENCH_BENCHMARK_URL` and, if required, `CODEBENCH_BENCHMARK_API_KEY` in
its private environment. First measure the backend during a quiet window,
then repeat against LiteLLM at the candidate cap. Use `--concurrency` to sweep
limits and `--requests-per-workload` for repetitions. The script uses synthetic
prompts and tool calls and emits throughput, failures and per-workload p95
latency. Change the seed for a second trial. Judge any latency increase against
the absolute cost for the workload, as well as against its baseline.

The initial server reported vLLM telemetry. In the 60-request-per-setting
recheck, concurrency **2** raised throughput from **0.847 to 1.426 req/s**
and **87.47 to 148.02 output tok/s**. Its p95 costs were +0.281 s for
discovery, +0.359 s for labeling and +0.328 s for rules. At concurrency 3,
throughput rose to 1.854 req/s, but labeling and rules p95 were each more
than 0.65 s above baseline. A wider sweep reached 3.663 req/s at 16, with
5.511 s rules p95; hardware saturation was not established.

Use the private `.env.litellm` template for settings. For Luna, provision its
dedicated ChatGPT token in the `litellm-data` volume at
`/var/lib/codebench-litellm/chatgpt/auth.json` with `0600` permissions;
LiteLLM refreshes it in place. The [host smoke instructions](../../tools/labeling_gateway/README.md)
describe how to obtain a separate credential. No Luna credential is required
for Qwen. Never put the upstream URL or master key in the worker environment.

Before changing the cap or replacing the proxy, drain pipeline work and
check backend metrics for zero running and queued generations. Use
`docker compose up --no-deps --wait litellm` from the published release and
private deployment environment. Do not start a parallel production proxy.
The shared-stack E2E runner disables the deployed inference route for its
synthetic runs. To test the actual proxy and queue with a local synthetic
upstream, run the proxy image with `--network none --entrypoint python`
and `/opt/codebench-litellm/test_proxy.py`.
