# LiteLLM Proxy for Luna labeling

This is a host-only LiteLLM configuration, not a service deployment. There is
one alias and one upstream: `gpt-6-luna` → `chatgpt/gpt-6-luna`. The alias is
not evidence of upstream identity: the pinned Chat-to-Responses bridge sets
the Chat response `model` from the requested model, not the upstream
Responses `model`. A matching labeler or jury envelope therefore establishes
compatibility with CodeBench's exact-string check, not independent attestation
of which model served a live request.

## Install and sign in on the host

Use the pinned [1.110.3 release](https://github.com/BerriAI/litellm/releases/tag/v1.110.3)
and PyPI distributions, not a floating tag. The pin excludes known compromised
versions `1.82.7`, `1.82.8`, and `1.107.0`; check the
[upstream advisories](https://github.com/BerriAI/litellm/security/advisories)
before provisioning or changing it.

```sh
gateway_venv="$HOME/.local/share/codebench/litellm-1.110.3"
uv venv "$gateway_venv"
uv pip install --index-url https://pypi.org/simple \
  --python "$gateway_venv/bin/python" -r tools/labeling_gateway/requirements.txt
```

Check only whether
`${CHATGPT_TOKEN_DIR:-$HOME/.config/litellm/chatgpt}/${CHATGPT_AUTH_FILE:-auth.json}`
exists. If it does, use it in place with the same host account that owns it.
For a new gateway-owned login, set a dedicated private directory before
running the documented sign-in:

```sh
umask 077
export CHATGPT_TOKEN_DIR="$HOME/.config/codebench/labeling-gateway/chatgpt"
install -d -m 700 "$CHATGPT_TOKEN_DIR"
```

If the file is absent, enable Codex device-code login for the
account/workspace and run this
[documented sign-in](https://docs.litellm.ai/docs/providers/chatgpt#sign-in-before-starting-the-proxy)
in a human terminal. The command does not print the returned access token.

```sh
"$gateway_venv/bin/python" -c 'from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()'
```

Use the same `CHATGPT_TOKEN_DIR` when starting the proxy. Do not start it
before sign-in. Do not open, copy, export, or mount the login file into a
worker. LiteLLM refreshes it in place. Do not reuse OmO's credentials or
configure a provider API key, provider URL override, callback, debug logging,
or another model.

## Foreground loopback only

Supply a strong `LITELLM_MASTER_KEY` from the host's private environment.
Do not enable shell tracing or echo it. Keep it on the host: it is a proxy
administrator key, not a worker credential.

```sh
test -n "${LITELLM_MASTER_KEY:-}" &&
test -f "${CHATGPT_TOKEN_DIR:-$HOME/.config/litellm/chatgpt}/${CHATGPT_AUTH_FILE:-auth.json}" &&
LITELLM_LOG=ERROR LITELLM_TELEMETRY=False LITELLM_LOCAL_MODEL_COST_MAP=True \
  "$gateway_venv/bin/litellm" --config tools/labeling_gateway/litellm.yaml \
  --host 127.0.0.1 --port 4000 --num_workers 1
```

Stop the foreground process with Ctrl-C after verification. This example
doesn't provision worker networking or a database. LiteLLM needs a database
for a model-scoped virtual key. Before allowing worker access, arrange a
private reachable URL and provision a virtual key scoped to `gpt-6-luna`;
don't give the worker the master key. The example loopback address is not
worker-reachable from a normal container.

Use the same generic model object in `labeling.batch.jury.model` and
`labeling.batch.labeler_model`:

```json
{
  "provider": "openai_compatible",
  "base_url": "http://127.0.0.1:4000/v1",
  "model": "gpt-6-luna",
  "api_key_env": "CODEBENCH_LITELLM_API_KEY",
  "structured_output": "json_schema"
}
```

The worker's `CODEBENCH_LITELLM_API_KEY` holds only the scoped proxy key.
Leave `temperature` and vendor-specific request options unset. The ChatGPT
provider in this pin forwards `max_completion_tokens` as `max_output_tokens`
([release notes](https://docs.litellm.ai/release_notes/v1.110.0/v1-110-0)).
The provider guide still describes the older stripping behavior. Keep the
token field in the acceptance probes to catch a live upstream rejection.
There are no configured fallbacks, retries, or external logging callbacks,
and callback message/key redaction is enabled.

## Operator acceptance probes

With the foreground proxy running, use an authorized key from your private
terminal. This sends only the synthetic requests checked in here; run it once
for each file. The header goes via standard input, not curl's argument list.
The check prints only envelope identity and finish reason on success.

```sh
test -n "${LITELLM_MASTER_KEY:-}" || exit 1
for probe in jury producer; do
  printf 'Authorization: Bearer %s\n' "$LITELLM_MASTER_KEY" |
    curl --silent --show-error --fail --max-time 180 -H @- \
      -H 'Content-Type: application/json' \
      --data-binary "@tools/labeling_gateway/$probe-probe.json" \
      http://127.0.0.1:4000/v1/chat/completions |
    jq -e --arg probe "$probe" '
      select(.model == "gpt-6-luna" and (.choices | length == 1)) |
      .choices[0] as $choice |
      select($choice.message.refusal == null) |
      select(if $probe == "jury" then
        $choice.finish_reason == "stop" and
        ($choice.message.content | fromjson) == {"verdict":"agree"}
      else
        $choice.finish_reason == "tool_calls" and
        ($choice.message.tool_calls | length == 1) and
        $choice.message.tool_calls[0].function.name == "finalize" and
        ($choice.message.tool_calls[0].function.arguments | fromjson) == {"verdict":"agree"}
      end) |
      {probe: $probe, model, finish_reason: $choice.finish_reason}' || exit 1
done
```

`finalize` is returned as tool-call data; LiteLLM does not execute it.
The loopback fixture returned a strict verdict as `stop` and a strict
forced `finalize` as `tool_calls`. The captured upstream requests contained
`text.format.strict: true` and `tools[0].strict: true`, respectively. A
refusal-only upstream response came back as HTTP 200 with `stop`, no
verdict content and no `message.refusal` marker; the jury's typed verdict
validation must reject it. An incomplete upstream response mapped to
`length`. The producer must still require exactly one valid `finalize`
call. The ChatGPT provider strips `parallel_tool_calls` independently of
`drop_params`.

The solo profile's `StrictSolo.prepare` adds `function.strict: true` and
normalizes each tool's parameters before sending. It removes the vendor-only
`chat_template_kwargs` and requests `parallel_tool_calls: false`. Although
the proxy drops that flag upstream, `SoloTurn.validate` still requires
one complete offered call and checks its arguments against the strict
schema. The synthetic fixture does not verify subscription eligibility,
upstream acceptance, or the live upstream model identity.

## Private live acceptance and identity check

Run this from the canonical checkout with Bash after LiteLLM sign-in.
It runs only the two checked-in inert Chat requests through the proxy and
one strict native Responses request through the documented LiteLLM host
SDK. It prints status and envelope metadata only; credentials, request
bodies, raw responses and proxy logs are not printed. The third request
skips the proxy alias and checks the provider's Responses `model` separately:
the Chat alias does not attest upstream identity.

```bash
bash <<'PROBE'
set +x
set -euo pipefail
gateway_venv="${GATEWAY_VENV:-$HOME/.local/share/codebench/litellm-1.110.3}"
export CHATGPT_TOKEN_DIR="${CHATGPT_TOKEN_DIR:-$HOME/.config/codebench/labeling-gateway/chatgpt}"
test -f "$CHATGPT_TOKEN_DIR/${CHATGPT_AUTH_FILE:-auth.json}"
test "$("$gateway_venv/bin/python" -c 'from importlib.metadata import version; print(version("litellm"))')" = 1.110.3
unset CHATGPT_API_BASE OPENAI_CHATGPT_API_BASE DATABASE_URL
export LITELLM_LOG=ERROR LITELLM_TELEMETRY=False LITELLM_LOCAL_MODEL_COST_MAP=True
port=40181
base="http://127.0.0.1:$port"
test -z "$(ss -H -ltn "sport = :$port")"
LITELLM_MASTER_KEY="sk-$("$gateway_venv/bin/python" -c 'import secrets; print(secrets.token_hex(32))')"
export LITELLM_MASTER_KEY
"$gateway_venv/bin/litellm" --config tools/labeling_gateway/litellm.yaml \
  --host 127.0.0.1 --port "$port" --num_workers 1 >/dev/null 2>&1 &
pid=$!
cleanup() {
  local status=$?
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  if test -n "$(ss -H -ltn "sport = :$port")"; then
    printf 'Listener cleanup failed on port %s\n' "$port" >&2
    exit 1
  fi
  printf 'No listener remains on port %s\n' "$port"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=false
for ((attempt = 0; attempt < 80; attempt++)); do
  kill -0 "$pid" 2>/dev/null || break
  if curl --silent --fail --noproxy '*' --max-time 1 "$base/health/liveliness" >/dev/null; then
    ready=true
    break
  fi
  sleep .25
done
if ! "$ready"; then
  printf 'Proxy did not become ready\n' >&2
  exit 1
fi

post_probe() {
  local route=$1 request=$2 reply status
  reply=$(printf 'Authorization: Bearer %s\n' "$LITELLM_MASTER_KEY" |
    curl --silent --noproxy '*' --max-time 60 -H @- \
      -H 'Content-Type: application/json' --data-binary "$request" \
      --write-out $'\n%{http_code}' "$base/v1/$route") || return 1
  status=${reply##*$'\n'}
  printf '%s HTTP %s\n' "$route" "$status" >&2
  test "$status" = 200 || return 1
  printf '%s' "${reply%$'\n'*}"
}

result=0
for probe in jury producer; do
  if ! post_probe chat/completions "@tools/labeling_gateway/$probe-probe.json" |
    jq -e --arg probe "$probe" '
      select(.model == "gpt-6-luna" and (.choices | length == 1)) |
      .choices[0] as $choice |
      select($choice.message.refusal == null) |
      select(if $probe == "jury" then
        $choice.finish_reason == "stop" and
        (try ($choice.message.content | fromjson) catch null) == {"verdict":"agree"}
      else
        $choice.finish_reason == "tool_calls" and
        ($choice.message.tool_calls | length == 1) and
        $choice.message.tool_calls[0].function.name == "finalize" and
        (try ($choice.message.tool_calls[0].function.arguments | fromjson) catch null) == {"verdict":"agree"}
      end) |
      {probe: $probe, chat_alias: .model, finish_reason: $choice.finish_reason}' 2>/dev/null; then
    printf '%s verdict or tool check failed\n' "$probe" >&2
    result=1
  fi
done

request=$(jq -c '{model: ("chatgpt/" + .model), input: .messages, stream: false, text: {format:
  ({type: .response_format.type} + .response_format.json_schema)}}' \
  tools/labeling_gateway/jury-probe.json)
if ! timeout 65s "$gateway_venv/bin/python" -c '
import contextlib
import json
import sys

request = json.load(sys.stdin)
with contextlib.redirect_stdout(sys.stderr):
    from litellm import responses

    response = responses(**request, timeout=60)
print(response.model_dump_json())
' <<< "$request" 2>/dev/null |
  jq -e '
    {
      probe: "native_responses",
      upstream_model: (.model | if type == "string" and test("^gpt-[a-z0-9.-]+$") then . else null end),
      upstream_status: (.status | if IN("completed", "incomplete", "failed", "cancelled", "queued", "in_progress")
        then . else null end),
      verdict_valid: (
        .error == null and .incomplete_details == null and
        ([.output[]? | .content[]? | select(.type == "refusal")] | length == 0) and
        ([.output[]? | .content[]? | select(.type == "output_text") |
          try (.text | fromjson) catch null] == [{"verdict":"agree"}]))
    } |
    ., (if .upstream_model == "gpt-6-luna" and .upstream_status == "completed" and .verdict_valid
      then empty else false end)' 2>/dev/null; then
  printf 'Native Responses identity, status, or verdict check failed\n' >&2
  result=1
fi
exit "$result"
PROBE
```
