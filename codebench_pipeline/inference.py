from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import uuid
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Final, TypeVar
from urllib.error import HTTPError, URLError

from pydantic import BaseModel, JsonValue, TypeAdapter

from .agent_events import InferenceError, parse_json
from .model_config import ModelConfig
from .native_tool_intents import (
    PROVENANCE,
    NativeToolRequest,
    ToolIntents,
    native_assistant_text,
    native_environment,
    verify_native_model,
)
from .openai_transport import complete, inference_agent, inference_gateway, parse_completion, strict_schema

T = TypeVar("T", bound=BaseModel)
JSON: Final = TypeAdapter(JsonValue)


def _json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save(path: Path, text: str, key: str | None) -> None:
    if key:
        for representation in (key, json.dumps(key, ensure_ascii=False)[1:-1], json.dumps(key)[1:-1]):
            text = text.replace(representation, "[REDACTED]")
    with path.open("x", encoding="utf-8") as stream:
        _ = stream.write(text)


def _native(
    prompt: tuple[str, str], config: ModelConfig, receipt: dict[str, JsonValue], *, exact_model: bool
) -> str:
    if inference_gateway():
        raise InferenceError("Native inference is unavailable when the shared inference gateway is configured")
    system, user = prompt
    with tempfile.TemporaryDirectory(prefix="codebench-typed-infer-") as temporary:
        workdir = Path(temporary)
        system_file = workdir / "system.txt"
        _save(system_file, system, None)
        command = [
            os.environ.get("CODEBENCH_OMO_EXECUTABLE", "senpi"),
            "--print",
            "--mode",
            "json",
            "--model",
            config.model,
            "--thinking",
            "low",
            "--no-tools",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--no-session",
            "--offline",
            "--approve",
            "--system-prompt",
            str(system_file),
            "-",
        ]
        environment = native_environment(workdir, receipt)
        if exact_model:
            verify_native_model(config.model, command[0], environment)
            provider, _, model_id = config.model.partition("/")
            command[command.index("--model") + 1] = model_id
            command[1:1] = ["--provider", provider]
        receipt["command"] = list[JsonValue](command)
        receipt["structured_output_enforcement"] = "prompt_and_local_validation"
        receipt["generation_controls"] = "native_cli_defaults"
        try:
            process = subprocess.run(
                command,
                input=user,
                text=True,
                capture_output=True,
                cwd=temporary,
                env=environment,
                timeout=config.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            for name, stream in (("stdout", error.stdout), ("stderr", error.stderr)):
                if stream is not None:
                    data: bytes = stream.encode("utf-8") if isinstance(stream, str) else stream
                    receipt[f"{name}_sha256"] = hashlib.sha256(data).hexdigest()
            raise InferenceError("Native inference timed out") from None
    receipt["exit_code"] = process.returncode
    receipt["stdout_sha256"] = _hash(process.stdout)
    receipt["stderr_sha256"] = _hash(process.stderr)
    if process.returncode:
        raise InferenceError("Native inference process failed")
    return native_assistant_text(process.stdout, config.model, receipt)


def typed_request(schema: type[BaseModel], system: str, prompt: str, config: ModelConfig) -> str:
    response_schema = JSON.validate_python(schema.model_json_schema())
    user = (
        prompt + "\nReturn only one complete JSON value conforming to this schema:\n" + _json(response_schema)
    )
    response_format: JsonValue = {"type": "json_object"}
    if config.provider == "openai_compatible" and config.structured_output == "json_schema":
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "typed_response",
                "strict": True,
                "schema": strict_schema(response_schema),
            },
        }
    request: dict[str, JsonValue] = {
        "model": config.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": response_format,
        "max_completion_tokens": config.max_output_tokens,
    }
    if config.temperature is not None:
        request["temperature"] = config.temperature
    return _json(request)


@inference_agent("evaluation")
def infer_typed(
    schema: type[T],
    system: str,
    prompt: str,
    config: ModelConfig,
    out: Path,
    *,
    require_exact_model: bool = False,
    receipt_only: bool = False,
) -> T:
    """Run one isolated invocation; ``out`` must not already exist.

    OpenAI-compatible providers enforce the selected response format and local
    strict validation. Native uses CLI generation defaults and prompted schemas,
    matching the existing native runner, with its own configured process timeout.
    """
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipt: dict[str, JsonValue] = {
        "invocation_id": str(uuid.uuid4()),
        "provider_config": JSON.validate_json(config.model_dump_json()),
        "requested_model": config.model,
        "actual_model": None,
        "started_at": datetime.now(UTC).isoformat(),
        "status": "failed",
        "tools_enabled": False,
        "session_saved": False,
    }
    key: str | None = None
    try:
        if inference_gateway() and config.provider == "openai_compatible":
            key = os.environ.get("CODEBENCH_LITELLM_API_KEY")
        elif config.api_key_env is not None:
            key = os.environ.get(config.api_key_env)
            if not key or not key.strip() or "\r" in key or "\n" in key:
                raise InferenceError("Configured API key environment variable is missing or invalid")
        response_schema = JSON.validate_python(schema.model_json_schema())
        schema_text = _json(response_schema)
        user = prompt + "\nReturn only one complete JSON value conforming to this schema:\n" + schema_text
        receipt["schema_sha256"] = _hash(schema_text)
        receipt["input_sha256"] = _hash(_json({"system": system, "prompt": prompt}))
        if not receipt_only:
            _save(out / "schema.json", schema_text + "\n", key)
            _save(out / "input.json", _json({"system": system, "prompt": prompt}) + "\n", key)
        body = typed_request(schema, system, prompt, config)
        receipt["request_sha256"] = _hash(body)
        if not receipt_only:
            _save(out / "request.json", body + "\n", key)
        match config.provider:
            case "native":
                text = _native((system, user), config, receipt, exact_model=require_exact_model)
            case "openai_compatible":
                if config.base_url is None:
                    raise InferenceError("OpenAI-compatible base URL is required")
                url = config.base_url.rstrip("/") + "/chat/completions"
                response = complete(url, body.encode("utf-8"), key, config.timeout_seconds)
                receipt["provider_request_id"] = response.request_id
                receipt["raw_response_sha256"] = hashlib.sha256(response.body).hexdigest()
                if not receipt_only:
                    _save(out / "raw_response.json", response.body.decode("utf-8", errors="replace"), key)
                completion = parse_completion(response.body.decode("utf-8"))
                receipt["provider_invocation_id"] = completion.id
                receipt["actual_model"] = completion.model
                if require_exact_model and completion.model != config.model:
                    raise InferenceError("Observed inference model differs from requested model")
                text = completion.text()
                if not receipt_only:
                    _save(out / "response.txt", text, key)
        _ = parse_json(text)
        result = schema.model_validate_json(text, strict=True, extra="forbid")
        if not receipt_only:
            _save(out / "response.json", result.model_dump_json() + "\n", key)
        receipt["status"] = "validated"
        return result
    except HTTPError as error:
        receipt["http_status"] = error.code
        with error:
            payload = error.read()
        if not receipt_only:
            _save(out / "raw_response.txt", payload.decode("utf-8", errors="replace"), key)
        receipt["error"] = "Provider HTTP request failed"
        raise InferenceError("Provider HTTP request failed") from None
    except (OSError, URLError, HTTPException, ValueError, InferenceError) as error:
        receipt["error_type"] = type(error).__name__
        if config.provider == "openai_compatible" and not receipt_only:
            receipt["error"] = str(error)
        elif isinstance(error, InferenceError):
            receipt["error"] = str(error)
        raise InferenceError("Typed inference failed; inspect the redacted evidence receipt") from None
    finally:
        receipt["ended_at"] = datetime.now(UTC).isoformat()
        _save(out / "receipt.json", _json(receipt) + "\n", key)


def native_tool_complete(body: bytes, config: ModelConfig, out: Path) -> bytes:
    """Translate an isolated native typed result into host-only tool intents."""
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    invocation_id = f"native-adapter-{uuid.uuid4().hex}"
    receipt: dict[str, JsonValue] = {
        "invocation_id": invocation_id,
        "provenance": PROVENANCE,
        "requested_model": config.model,
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "status": "failed",
    }
    try:
        provider, separator, model = config.model.partition("/")
        if config.provider != "native" or not separator or not provider.strip() or not model.strip():
            raise InferenceError("A provider-qualified native model is required")
        request = NativeToolRequest.model_validate(parse_json(body.decode("utf-8")))
        if request.model != config.model:
            raise InferenceError("Request model differs from configured native model")
        system, user = request.prompt()
        receipt["native_receipt"] = "native/receipt.json"
        intents = infer_typed(
            ToolIntents, system, user, config, out / "native", require_exact_model=True, receipt_only=True
        )
        response = _json(request.completion(invocation_id, intents)).encode("utf-8")
        receipt["response_sha256"] = hashlib.sha256(response).hexdigest()
        receipt["status"] = "validated"
        return response
    except (ValueError, InferenceError) as error:
        receipt["error_type"] = type(error).__name__
        if isinstance(error, InferenceError):
            receipt["error"] = str(error)
        raise InferenceError("Native tool-intent inference failed; inspect the adapter receipt") from None
    finally:
        _save(out / "receipt.json", _json(receipt) + "\n", None)
