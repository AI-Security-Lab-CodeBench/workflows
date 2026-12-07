"""Bounded passage retrieval over a single labeling row's saved publisher pages."""

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from codebench_pipeline.labeling_extraction import ExtractedRange
from codebench_pipeline.live_grounding import LivePage
from codebench_pipeline.storage import IntegrityError, fingerprint

SEARCH_TOOL = "search_saved_docs"
SHORTLIST = 20
RETURNED = 4
MAX_PASSAGE = 1200
type SearchMode = Literal["keyword", "hybrid", "reranked"]
type Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_HEADING = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+(.+)$")
_BREAK = re.compile(r"\n[ \t]*\n")
_TERM = re.compile(r"(?<![\w-])--?[\w-]+|[\w]+(?:-[\w]+)*")


class SavedDocQuery(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=340)
    document: Digest | None


class SavedSpan(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    page_id: Digest
    span: ExtractedRange

    def quote(self, candidate_id: str, page: LivePage) -> str:
        quote = page.content[self.span.start:self.span.end]
        if (self.page_id != page.identity or page.candidate_ids != (candidate_id,)
                or self.span.end > len(page.content) or len(quote) > MAX_PASSAGE or not quote.strip()):
            raise IntegrityError("Saved passage does not match the candidate's original fetch")
        return quote

    def reference(self, candidate_id: str) -> str:
        return fingerprint(["saved-document-span-v1", candidate_id, self.page_id, self.span.start, self.span.end])


@dataclass(frozen=True, slots=True)
class Passage:
    source: SavedSpan
    heading: str
    quote: str

    @property
    def text(self) -> str:
        return f"{self.heading}\n{self.quote}" if self.heading else self.quote


def _chunks(content: str) -> Iterable[tuple[int, int, str]]:
    headings = list(_HEADING.finditer(content))
    sections = [(0, ""), *((heading.end(), heading[1].strip()) for heading in headings)]
    for index, (start, heading) in enumerate(sections):
        end = headings[index].start() if index < len(headings) else len(content)
        blocks = [(line.start(), line.end()) for line in _BREAK.finditer(content, start, end)] + [(end, end)]
        for boundary, next_start in blocks:
            block = content[start:boundary]
            if block.rstrip().endswith(":") and content[next_start:end].lstrip().startswith(("```", "~~~")):
                # Syntax examples often have a separate explanatory lead-in.
                continue
            cursor = start + len(block) - len(block.lstrip())
            stop_at = start + len(block.rstrip())
            while stop_at - cursor > MAX_PASSAGE:
                stop = cursor + MAX_PASSAGE
                boundary = max(content.rfind("\n", cursor + 600, stop), content.rfind(" ", cursor + 600, stop))
                stop = boundary if boundary >= 0 else stop
                yield cursor, stop, heading
                remainder = content[stop:stop_at]
                cursor = stop + len(remainder) - len(remainder.lstrip())
            if cursor < stop_at:
                yield cursor, stop_at, heading
            start = next_start


def _terms(text: str) -> list[str]:
    return [word if word.startswith("-") else word.casefold() for word in _TERM.findall(text)]


def _keyword(query: str, texts: Sequence[str]) -> list[int]:
    docs = [Counter(_terms(text)) for text in texts]
    sizes = [sum(counts.values()) for counts in docs]
    mean = sum(sizes) / len(sizes) or 1
    terms = set(_terms(query))
    frequencies = Counter(term for counts in docs for term in terms & counts.keys())
    weights = {term: math.log1p((len(docs) - df + 0.5) / (df + 0.5))
               * (3 if term.startswith("-") else 1) for term, df in frequencies.items()}
    scores: list[float] = []
    for size, counts in zip(sizes, docs, strict=True):
        scale = 1.2 * (0.25 + 0.75 * size / mean)
        scores.append(sum(weights[term] * 2.2 * counts[term] / (counts[term] + scale)
                          for term in sorted(terms & counts.keys())))
    return [i for i in sorted(range(len(docs)), key=lambda i: (-scores[i], i)) if scores[i] > 0]


@dataclass(frozen=True, slots=True)
class PassageSearch:
    shortlist: tuple[Passage, ...]
    results: tuple[Passage, ...]


def search_passages(
    query: SavedDocQuery, pages: Iterable[LivePage], *, mode: SearchMode,
    exclude: Iterable[str] = (),
    semantic: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    rerank: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
) -> PassageSearch:
    seen = set(exclude)
    passages: list[Passage] = []
    for page in sorted(pages, key=lambda page: (page.request_index, page.identity)):
        page_id = page.identity
        if query.document is not None and query.document != page_id:
            continue
        for start, end, heading in _chunks(page.content):
            quote = page.content[start:end]
            if quote not in seen:
                seen.add(quote)
                passages.append(Passage(SavedSpan(page_id=page_id, span=ExtractedRange(start=start, end=end)),
                                        heading, quote))
    if not passages:
        return PassageSearch((), ())
    texts = [passage.text for passage in passages]
    keyword = _keyword(query.question, texts)[:SHORTLIST]
    ranking = keyword
    if mode != "keyword":
        if semantic is None:
            raise ValueError("Hybrid search requires a local embedding model")
        scores = semantic(query.question, texts)
        dense = sorted(range(len(texts)), key=lambda i: (-scores[i], i))[:SHORTLIST]
        fused: dict[int, float] = {}
        for hits in (keyword, dense):
            for rank, i in enumerate(hits, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        ranking = sorted(fused, key=lambda i: (-fused[i], i))[:SHORTLIST]
    shortlist = tuple(passages[i] for i in ranking)
    if mode == "reranked" and ranking:
        if rerank is None:
            raise ValueError("Reranked search requires a local passage ranking model")
        scores = rerank(query.question, [texts[i] for i in ranking])
        ranking = [ranking[i] for i in sorted(range(len(ranking)), key=lambda i: (-scores[i], i))]
    return PassageSearch(shortlist, tuple(passages[i] for i in ranking[:RETURNED]))


def recover_spans(
    query: SavedDocQuery, pages: Iterable[LivePage], exclude: Iterable[str],
) -> tuple[SavedSpan, ...]:
    from codebench_pipeline.labeling_retrieval_models import load_retrieval_models

    models = load_retrieval_models()
    result = search_passages(query, pages, mode="reranked", exclude=exclude,
                             semantic=models.semantic, rerank=models.rerank)
    return tuple(passage.source for passage in result.results)


def passage_heading(page: LivePage, span: SavedSpan) -> str:
    return next((heading[1].strip()[:160]
                 for heading in reversed(list(_HEADING.finditer(page.content, 0, span.span.start)))), "")
