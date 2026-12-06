"""Run a single LiteLLM worker using an environment-supplied capacity limit."""

import json
import logging
import os
from pathlib import Path
from typing import TypedDict, cast
from urllib.parse import urlsplit

import yaml

_CONFIG = Path(__file__).with_name("config.yaml")


class Deployment(TypedDict):
    model_name: str
    litellm_params: dict[str, object]


class ProxyConfig(TypedDict):
    model_list: list[Deployment]


def integer_setting(name: str, maximum: int, default: str = "", *, minimum: int = 1) -> int:
    raw = os.environ.get(name, default)
    if not raw.isascii() or not raw.isdecimal() or not minimum <= int(raw) <= maximum:
        raise SystemExit(f"Set {name} to an integer in [{minimum}, {maximum}]")
    return int(raw)


def main() -> None:
    limit = integer_setting("CODEBENCH_QWEN_CONCURRENCY", 128)
    maximum_waiting = integer_setting("CODEBENCH_INFERENCE_MAX_WAITING_PER_ROLE", 128, "32")
    wait_seconds = integer_setting("CODEBENCH_INFERENCE_WAIT_SECONDS", 600, "90")
    retries = integer_setting("CODEBENCH_QWEN_MAX_RETRIES", 3, "3", minimum=0)
    retry_base = integer_setting("CODEBENCH_QWEN_RETRY_BASE_SECONDS", 10, "5")
    state_dir = Path(os.environ["CODEBENCH_INFERENCE_STATE_DIR"])
    if not state_dir.is_dir() or not os.access(state_dir, os.W_OK):
        raise SystemExit("The inference state directory must be writable and persist across replacement")
    backend = urlsplit(os.environ["CODEBENCH_QWEN_BACKEND_URL"])
    if (
        backend.scheme not in {"http", "https"} or not backend.hostname
        or backend.username or backend.password or backend.query or backend.fragment or backend.path != "/v1"
    ):
        raise SystemExit("CODEBENCH_QWEN_BACKEND_URL must be an HTTP(S) base URL ending in /v1")
    worker = os.environ["CODEBENCH_LITELLM_API_KEY"]
    admin = os.environ["LITELLM_MASTER_KEY"]
    if len(worker) < 32 or len(admin) < 32 or worker == admin:
        raise SystemExit("Set distinct inference and LiteLLM administrator keys of at least 32 characters")
    from gateway_auth import QWEN_MODEL, available_models

    models = available_models()
    config = cast(ProxyConfig, yaml.safe_load(_CONFIG.read_text(encoding="utf-8")))  # pyright: ignore[reportUnknownMemberType]
    config["model_list"] = [deployment for deployment in config["model_list"] if deployment["model_name"] in models]
    config["model_list"][0]["litellm_params"]["max_parallel_requests"] = limit
    if not os.environ.get("CODEBENCH_QWEN_API_KEY"):
        config["model_list"][0]["litellm_params"]["api_key"] = "unused"
    rendered = Path("/tmp/codebench-litellm/config.yaml")
    rendered.parent.mkdir(mode=0o700, exist_ok=True)
    rendered.write_text(json.dumps(config))
    # LiteLLM resolves custom_auth relative to the generated configuration.
    rendered.with_name("gateway_auth.py").unlink(missing_ok=True)
    rendered.with_name("gateway_auth.py").symlink_to(_CONFIG.with_name("gateway_auth.py"))
    os.environ["CONFIG_FILE_PATH"] = str(rendered)
    # Import the app after configuring its existing proxy lifespan.
    import uvicorn
    from admission import Admission
    from litellm.proxy.proxy_server import app
    from qwen_telemetry import QwenTelemetry

    # LiteLLM's built-in exception traces can contain the private upstream URL
    # and response body. The configured callback still returns an HTTP status.
    logging.getLogger("LiteLLM Proxy").setLevel(logging.CRITICAL)
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    app.add_middleware(
        Admission, qwen_limit=limit, maximum_waiting=maximum_waiting, queue_timeout=wait_seconds, state_dir=state_dir,
        qwen_max_retries=retries, qwen_retry_base_seconds=retry_base,
        telemetry=QwenTelemetry(
            backend.geturl(), os.environ.get("CODEBENCH_QWEN_API_KEY"),
            integer_setting("CODEBENCH_QWEN_MAX_KV_PERCENT", 50, "50"),
            model_name=os.environ.get("CODEBENCH_QWEN_METRICS_MODEL") or QWEN_MODEL,
        ),
    )
    uvicorn.run(app, host="0.0.0.0", port=4000, workers=1, access_log=False, timeout_graceful_shutdown=890)


if __name__ == "__main__":
    main()
