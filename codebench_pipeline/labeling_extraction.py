"""Keenable structured fetch: evidence is selected by the provider and verified against the same read."""

import json
from hashlib import sha256
from typing import Annotated, Final, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from codebench_pipeline.keenable_policy import KeenableError
from codebench_pipeline.keenable_provider import admit_tool_dispatch

_ENDPOINT: Final = "https://api.keenable.ai/v1/fetch"
type EvidenceFacet = Literal["syntax", "effect", "condition"]
type _Quote = Annotated[str, Field(min_length=1, max_length=1200)]


class ExtractedRange(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def positive_length(self) -> "ExtractedRange":
        if self.end <= self.start:
            raise ValueError("Empty extraction range")
        return self


class _Selection(BaseModel):
    model_config = ConfigDict(strict=True)

    quotes: tuple[_Quote, ...] = Field(max_length=8)


class _Result(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    url: str
    content: str | None = None
    structured: _Selection | None = None
    answer_error: object | None = None
    error: object | None = None


class _Envelope(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    results: tuple[_Result] = Field(min_length=1, max_length=1)


class ExtractedPage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    url: str
    content: str
    ranges: tuple[ExtractedRange, ...]


def verify_extraction(body: bytes) -> ExtractedPage:
    page = _Envelope.model_validate_json(body).results[0]
    if page.error is not None:
        raise KeenableError("provider_fetch_failed")
    if page.answer_error is not None or page.structured is None or not page.content:
        raise KeenableError("provider_extraction_failed")
    ranges: list[ExtractedRange] = []
    for quote in dict.fromkeys(page.structured.quotes):
        start = page.content.find(quote)
        if not quote.strip() or start < 0 or page.content.find(quote, start + 1) != -1:
            continue
        ranges.append(ExtractedRange(start=start, end=start + len(quote)))
    if page.structured.quotes and not ranges:
        raise KeenableError("unverifiable_extracted_quote")
    return ExtractedPage(url=page.url, content=page.content, ranges=tuple(ranges))


async def fetch_evidence(
    key: str, url: str, facet: EvidenceFacet, public_terms: tuple[str, ...], maximum: int
) -> tuple[ExtractedPage, str, int]:
    # Free-form judge feedback and row context are never sent to the extraction service.
    schema = _Selection.model_json_schema()
    schema["description"] = (
        f"Find publisher statements about {facet} relevant to these public documentation terms: "
        f"{json.dumps(public_terms)}. Copy short contiguous passages verbatim, including conditions. "
        "Include enough context to identify each quote uniquely. Use an empty list if unsupported."
    )
    payload = {
        "urls": [url],
        "content": {"schema": schema, "max_chars": min(20_000, maximum)},
        "retrieval": {"max_age_hours": 0},
    }
    request = json.dumps(payload, separators=(",", ":")).encode()
    # LiveGrounding enforces the configured timeout across dispatch and response.
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None) as client:
        await admit_tool_dispatch(request)
        async with client.stream(
            "POST", _ENDPOINT, content=request, headers={"X-API-Key": key, "Content-Type": "application/json"}
        ) as response:
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > maximum:
                    raise KeenableError("provider_response_budget")
                body.extend(chunk)
    raw = bytes(body)
    return verify_extraction(raw), sha256(raw).hexdigest(), len(raw)
