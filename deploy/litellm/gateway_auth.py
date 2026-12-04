"""Keep the pipeline key scoped to the two configured inference routes."""

import hmac
import logging
import os
from typing import cast

from fastapi import HTTPException, Request
from litellm import ModelResponse
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

ROUTES = {"/v1/chat/completions", "/v1/responses"}
QWEN_MODEL = "qwen38-27b-fp8"
TOOL_LENGTH_HEADER = "x-codebench-tool-length"
LUNA_MODEL = "gpt-6-luna"
# Only accept protocol fields used by CodeBench. LiteLLM also supports request
# fields for changing credentials, API bases, routing and upstream headers.
_FIELDS = {
    "model", "messages", "input", "instructions", "temperature", "top_p", "seed", "stream",
    "max_tokens", "max_completion_tokens", "max_output_tokens", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "text", "chat_template_kwargs",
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
    if fields["model"] == QWEN_MODEL:
        budget = fields.get("max_completion_tokens", fields.get("max_tokens"))
        if path != "/v1/chat/completions" or type(budget) is not int or not 1 <= budget <= 8192:
            raise ValueError("Qwen requires chat completions with an output budget of 1–8192")
        return QWEN_MODEL
    return LUNA_MODEL


class PrivateUpstream(CustomLogger):
    async def async_post_call_response_headers_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: object,
        request_headers: dict[str, str] | None = None, litellm_call_info: dict[str, object] | None = None,
    ) -> dict[str, str] | None:
        # Admission owns retries and slot accounting. Signal before the HTTP
        # body starts so a discarded attempt never reaches the client.
        if isinstance(response, ModelResponse) and any(c.finish_reason == "length" for c in response.choices):
            return {TOOL_LENGTH_HEADER: "1"}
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
