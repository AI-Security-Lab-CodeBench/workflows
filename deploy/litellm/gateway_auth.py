"""Keep the pipeline key scoped to the two configured inference routes."""

import hmac
import os

from fastapi import HTTPException, Request
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

ROUTES = {"/v1/chat/completions", "/v1/responses"}
QWEN_MODEL = "qwen38-27b-fp8"
LUNA_MODEL = "gpt-6-luna"
_MODELS = [QWEN_MODEL, LUNA_MODEL]
# Only accept protocol fields used by CodeBench. LiteLLM also supports request
# fields for changing credentials, API bases, routing and upstream headers.
_FIELDS = {
    "model", "messages", "input", "instructions", "temperature", "top_p", "seed", "stream",
    "max_tokens", "max_completion_tokens", "max_output_tokens", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "text", "chat_template_kwargs",
}


async def authorize(request: Request, api_key: str) -> UserAPIKeyAuth:
    if not hmac.compare_digest(api_key.encode(), os.environ["CODEBENCH_LITELLM_API_KEY"].encode()):
        raise HTTPException(401, "Invalid inference credential")
    if request.method != "POST" or request.url.path not in ROUTES:
        raise HTTPException(403, "Credential is scoped to inference")
    return UserAPIKeyAuth(api_key=api_key, user_id="codebench-pipeline", models=_MODELS)


def inference_model(payload: object, path: str) -> str:
    if not isinstance(payload, dict) or payload.keys() - _FIELDS or payload.get("model") not in _MODELS:
        raise ValueError("Unsupported inference request")
    if payload.get("stream", False) is not False:
        raise ValueError("CodeBench inference routes require nonstreaming requests")
    if payload["model"] == QWEN_MODEL:
        budget = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if path != "/v1/chat/completions" or type(budget) is not int or not 1 <= budget <= 8192:
            raise ValueError("Qwen requires chat completions with an output budget of 1–8192")
        return QWEN_MODEL
    return LUNA_MODEL


class PrivateUpstream(CustomLogger):
    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None,
    ):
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
        return HTTPException(502, "Inference upstream is unavailable")


private_upstream = PrivateUpstream()
