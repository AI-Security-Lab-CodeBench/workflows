import json
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from codebench_pipeline.grounding_tools import GroundingCredentials, GroundingFiles, LiveGroundingConfig
from codebench_pipeline.live_grounding import LiveGrounding, LivePage, LiveReceipt


def test_extraction_preserves_same_fetch_and_refuses_unverified_quotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = "https://example.org/reference"
    text = "# Référence\nMeasure the selected object.\nNote.\nNote."
    calls = []
    responses = iter([
        {"content": text, "structured": {"quotes": ["Measure the selected object.", "Note.", "Fabricated."]}},
        {"content": text, "structured": {"quotes": ["Note."]}},
        {"content": text, "structured": {"quotes": ["It modifies the object."]}},
        {"content": text, "structured": {"quotes": []}},
        {"content": text, "answer_error": {"code": "summary_failed"}},
    ])

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["urls"] == [source] and request.url.path == "/v1/fetch"
        assert "schema" in body["content"] and "prompt" not in body["content"]
        if len(calls) == 1:
            description = body["content"]["schema"]["description"]
            assert '"selected", "object"' in description and "confidential-operand" not in description
        response = httpx.Response(200, json={"results": [{"url": source, **next(responses)}]})
        calls.append(response.content)
        return response

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    broker = LiveGrounding(
        LiveGroundingConfig(allowed_domains=["example.org"]),
        GroundingCredentials(keenable="synthetic-key"),
        GroundingFiles(tmp_path),
        limit=6,
        structured_fetch=True,
    )
    args = {"url": source, "candidate_ids": ["one"], "facet": "effect", "public_terms": []}
    for i, error in enumerate([None, "unverifiable_extracted_quote", "unverifiable_extracted_quote", None,
                                "provider_extraction_failed", "unverified_public_extraction_terms"]):
        args["public_terms"] = {1: ["selected object confidential-operand"], 5: ["confidential-operand"]}.get(i, [])
        receipt = broker.call("page_fetch", json.dumps(args), {"one"})
        assert receipt.error == error
        assert LiveReceipt.model_validate_json((tmp_path / f"operation-{i:03}/receipt.json").read_bytes()) == receipt
        if error is not None:
            assert receipt.page_id is None
            continue
        page = LivePage.model_validate_json((tmp_path / "pages" / f"{receipt.page_id}.json").read_bytes())
        assert page.identity == receipt.page_id and page.request_url == source and page.candidate_ids == ("one",)
        assert page.response_sha256 == receipt.response_sha256 == sha256(calls[-1]).hexdigest()
        quotes = [page.content[s.start:s.end] for s in page.extracted_ranges]
        assert quotes == (["Measure the selected object."] if i == 0 else [])
    assert len(calls) == 5
