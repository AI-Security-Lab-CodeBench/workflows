import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from re import fullmatch
from typing import Final

import httpx
from anyio import fail_after
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .keenable_policy import RESPONSE_BYTES, KeenableError
from .keenable_provider import admit_tool_dispatch
from .keenable_transport import TIMEOUT

_ENDPOINT: Final = "https://api.keenable.ai/mcp"
_SESSION_TRAILER: Final = (
    r"session_id: [A-Za-z0-9._~-]{1,128}"
    r"(?: \(send this as session_id on your next Keenable search or fetch call\))?"
)


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)

    url: str
    snippet: str
    description: str = ""


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)

    results: tuple[SearchHit, ...] = Field(max_length=50)


async def _before_request(request: httpx.Request) -> None:
    if request.method == "POST":
        message: object = json.loads(request.content)
        match message:
            case {"method": "tools/call"}:
                await admit_tool_dispatch(request.content)
            case _:
                return


@asynccontextmanager
async def search_session(api_key: str) -> AsyncGenerator[ClientSession]:
    """Connect to the fixed Keenable MCP endpoint without forwarding the key to a proxy."""
    if not fullmatch(r"[!-~]{1,512}", api_key):
        raise KeenableError("provider_credential_unavailable")
    async with httpx.AsyncClient(
        headers={"X-API-Key": api_key},
        timeout=TIMEOUT,
        trust_env=False,
    ) as http:
        http.event_hooks["request"].append(_before_request)
        async with (
            streamable_http_client(_ENDPOINT, http_client=http) as (reader, writer, _),
            ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=TIMEOUT)) as session,
        ):
            with fail_after(TIMEOUT):
                await session.initialize()
            yield session


def json_payload(result: CallToolResult) -> bytes:
    """Return the JSON block, ignoring only the provider's optional session metadata."""
    match result.content:
        case [TextContent(text=text)]:
            return text.encode()
        case [TextContent(text=text), TextContent(text=trailer)] if fullmatch(_SESSION_TRAILER, trailer):
            return text.encode()
        case _:
            raise KeenableError("provider_response_invalid")


async def search_snippets(
    session: ClientSession,
    query: str,
    limits: tuple[int, int],
    *,
    observe: Callable[[CallToolResult], None] | None = None,
    site: str | None = None,
    objective: str | None = None,
) -> SearchResult:
    """Search the index and validate the provider's JSON results."""
    max_results, snippet_max_length = limits
    with fail_after(TIMEOUT):
        result = await session.call_tool(
            "search_web_pages",
            arguments={
                "query": query,
                **({"site": site} if site else {}),
                **({"objective": objective} if objective else {}),
                "max_results": max_results,
                "snippet_max_length": snippet_max_length,
                "output_format": "json",
                "disable_cards": True,
            },
        )
    if observe is not None:
        observe(result)
    if result.isError:
        raise KeenableError("provider_search_failed")
    body = json_payload(result)
    if len(body) > RESPONSE_BYTES:
        raise KeenableError("provider_response_invalid")
    try:
        envelope = SearchResult.model_validate_json(body)
    except ValidationError:
        raise KeenableError("provider_response_invalid") from None
    if len(envelope.results) > max_results or any(
        len(hit.snippet) > snippet_max_length for hit in envelope.results
    ):
        raise KeenableError("provider_response_budget")
    return envelope
