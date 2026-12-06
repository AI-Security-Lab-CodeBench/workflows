"""Keep the pipeline key scoped to the two configured inference routes."""

import hmac
import logging
import os
from typing import cast

from fastapi import HTTPException, Request
from litellm import ModelResponse
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from tool_output import TOOL_ERROR_HEADER, required_tool, tool_error

ROUTES = {"/v1/chat/completions", "/v1/responses"}
QWEN_MODEL = "qwen4-35b-a3b-fp8"
LUNA_MODEL = "gpt-6-luna"
# Only accept protocol fields used by CodeBench. LiteLLM also supports request
# fields for changing credentials, API bases, routing and upstream headers.
_FIELDS = {
    "model", "messages", "input", "instructions", "temperature", "top_p", "seed", "stream",
    "max_tokens", "max_completion_tokens", "max_output_tokens", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "text", "chat_template_kwargs",
    "reasoning_effort", "thinking_token_budget",
}


def available_models() -> list[str]:
    return [QWEN_MODEL] if os.environ.get("CODEBENCH_LITELLM_QWEN_ONLY") == "1" else [QWEN_MODEL, LUNA_MODEL]


async def authorize(request: Request, api_key: str) -> UserAPIKeyAuth:
    if not hmac.compare_digest(api_key.encode(), os.environ["CODEBENCH_LITELLM_API_KEY"].encode()):
        raise HTTPException(401, "Invalid inference credential")
    if request.method != "POST" or request.url.path not in ROUTES:
        raise HTTPException(403, "Credential is scoped to inference")
    return UserAPIKeyAuth(api_key=api_key, user_id="codebench-pipeline", models=available_models())


def inference_model(payload: object, path: str) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Unsupported inference request")
    fields = cast(dict[str, object], payload)
    if fields.keys() - _FIELDS or fields.get("model") not in available_models():
        raise ValueError("Unsupported inference request")
    if fields.get("stream", False) is not False:
        raise ValueError("CodeBench inference routes require nonstreaming requests")
    if "reasoning_effort" in fields or "thinking_token_budget" in fields:
        bounded_qwen(fields)
    if fields["model"] == QWEN_MODEL:
        budget = fields.get("max_completion_tokens", fields.get("max_tokens"))
        if path != "/v1/chat/completions" or type(budget) is not int or not 1 <= budget <= 8192:
            raise ValueError("Qwen requires chat completions with an output budget of 1–8192")
        return QWEN_MODEL
    return LUNA_MODEL


def bounded_qwen(fields: dict[str, object]) -> int:
    """Validate opt-in generation controls before translating them for Qwen4."""
    effort, budget = fields.get("reasoning_effort"), fields.get("thinking_token_budget")
    total = fields.get("max_completion_tokens")
    if (
        fields.get("model") != QWEN_MODEL
        or effort not in ("medium", "high")
        or type(budget) is not int
        or not 1 <= budget <= (1536 if effort == "medium" else 4096)
        or type(total) is not int
        or not budget < total <= 8192
        or "max_tokens" in fields
        or "chat_template_kwargs" in fields
    ):
        raise ValueError("Invalid bounded Qwen generation controls")
    tools, output = fields.get("tools"), fields.get("response_format")
    if tools is not None:
        if (
            not isinstance(tools, list) or not tools or not required_tool(fields)
            or fields.get("parallel_tool_calls") is not False or output is not None
            or not all(
                isinstance(tool, dict) and isinstance(function := tool.get("function"), dict)
                and function.get("strict") is True
                and isinstance(function.get("name"), str)
                and isinstance(function.get("parameters"), dict)
                for tool in tools
            )
        ):
            raise ValueError("Bounded Qwen requires one strictly constrained tool call")
    elif (
        not isinstance(output, dict) or output.get("type") != "json_schema"
        or not isinstance(schema := output.get("json_schema"), dict) or schema.get("strict") is not True
        or not isinstance(schema.get("schema"), dict)
    ):
        raise ValueError("Bounded Qwen requires a strict structured response")
    return budget


class PrivateUpstream(CustomLogger):
    async def async_post_call_response_headers_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: object,
        request_headers: dict[str, str] | None = None, litellm_call_info: dict[str, object] | None = None,
    ) -> dict[str, str] | None:
        # Admission owns retries and slot accounting. Signal before the HTTP
        # body starts so a discarded attempt never reaches the client.
        if isinstance(response, ModelResponse) and (reason := tool_error(data, response)):
            return {TOOL_ERROR_HEADER: reason}
        return None

    async def async_post_call_failure_hook(
        self, request_data: dict[str, object], original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth, traceback_str: str | None = None,
    ) -> HTTPException:
        status = getattr(original_exception, "status_code", None)
        if status == 429:
            return HTTPException(429, "Inference capacity is currently unavailable", {"Retry-After": "2"})
        if status in {400, 413, 422}:
            text = str(original_exception).casefold()
            message = (
                "Model context length exceeded"
                if "context" in text and "length" in text else "Inference request was rejected"
            )
            return HTTPException(status, message)
        if status in {401, 403} and isinstance(original_exception, HTTPException):
            return HTTPException(status, "Inference request is not authorized")
        # Never log the exception message or traceback: both can contain
        # upstream URLs, response content or private prompt data.
        logging.getLogger("uvicorn.error").warning(
            "Inference upstream failed: exception=%s status=%s",
            type(original_exception).__name__, status if type(status) is int else "unknown",
        )
        return HTTPException(502, "Inference upstream is unavailable")


private_upstream = PrivateUpstream()
