"""Flag-level documentation for an invocation selected by the pattern capturer."""

import re
from dataclasses import dataclass, field
from typing import Final

from pydantic import Field, JsonValue, TypeAdapter

from codebench_pipeline.live_grounding import LiveGrounding, PageFetchInput, QueryInput
from codebench_pipeline.rules_capture_facts import PUBLIC_PROGRAMS
from codebench_pipeline.rules_capture_grounding import CaptureDocumentationEvidence
from codebench_pipeline.rules_contracts import Diagnostic, EvaluationError
from codebench_pipeline.typed_config import ConfigArtifact

# Public manual names, used solely to bound what may leave the worker. They
# are not exposed as operation choices and do not participate in matching.
PUBLIC_MANUALS: Final = frozenset(PUBLIC_PROGRAMS) | frozenset(
    "bash curl wget gpg ssh scp sftp rsync socat nc openssl python python3 node git tar lftp envsubst".split()
)
_OPTION = re.compile(r"(?:-[A-Za-z0-9]+|--[A-Za-z0-9][A-Za-z0-9-]*)")
_JSON = TypeAdapter(dict[str, JsonValue])


class GroundCommand(ConfigArtifact):
    seed: int = Field(ge=1)
    call: int = Field(ge=1, description="Choose a numbered invocation from manual_calls for that seed.")


class FlagMeaning(ConfigArtifact):
    flag: str
    meaning: str = Field(min_length=1, max_length=400, description="Meaning and operand consumed, or exactly 'unknown'.")
    quote: str = Field(max_length=400, description="A supporting verbatim passage from the returned excerpt. Empty when unknown.")


class CommandReading(ConfigArtifact):
    operation: str = Field(min_length=1, max_length=600, description="What the selected invocation requests in this context.")
    operands: str = Field(min_length=1, max_length=600, description="Role of its inputs, outputs and other arguments.")
    limits: str = Field(min_length=1, max_length=600, description="What the manual or the observed shell structure does not establish.")


class FlagReading(ConfigArtifact):
    flag: str
    meaning: str = Field(min_length=1, max_length=400, description="Meaning and operand consumed; use 'unknown' if unsupported.")
    passage: int | None = Field(ge=1, description="Number of the supporting manual passage, or null for unknown.")


class ExplainCommand(CommandReading):
    flags: tuple[FlagReading, ...]


class DocumentedCommand(CommandReading):
    page_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    flags: tuple[FlagMeaning, ...]


class CommandManualEvidence(ConfigArtifact):
    seed: int
    call: int
    row_id: str
    program: str
    option_words: tuple[str, ...]
    retrieval: CaptureDocumentationEvidence
    explanation: DocumentedCommand | None = None


@dataclass(frozen=True, slots=True)
class ManualInvocation:
    row_id: str
    program: str
    options: tuple[str, ...]


def _passages(content: str, flags: tuple[str, ...]) -> tuple[str, ...]:
    # Include literal sightings from the fetched page. A short cluster may
    # have individually documented members; this is retrieval, not parsing.
    terms = list(flags)
    terms.extend(f"-{c}" for f in flags if not f.startswith("--") and len(f) > 2 for c in f[1:])
    passages = [content[:400]]
    for term in dict.fromkeys(terms):
        found = re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", content)
        if found is not None:
            start = max(0, found.start()-90)
            passages.append(content[start:start+400])
    return tuple(dict.fromkeys(passages))[:11]


@dataclass(slots=True)
class PatternManual:
    live: LiveGrounding
    calls: dict[tuple[int, int], ManualInvocation]
    selected: GroundCommand | None = None
    page_id: str | None = None
    explanation: DocumentedCommand | None = None
    passages: tuple[str, ...] = ()
    flags: tuple[str, ...] = field(default=())
    explanation_attempts: int = 0

    def pending(self) -> bool:
        return self.page_id is not None and self.explanation is None and self.explanation_attempts < 2

    def ground(self, arguments: str) -> dict[str, JsonValue]:
        choice = GroundCommand.model_validate_json(arguments)
        invocation = self.calls.get((choice.seed, choice.call))
        if invocation is None or invocation.program not in PUBLIC_MANUALS or self.selected is not None:
            raise EvaluationError(Diagnostic(code="manual_scope", message="Select an available seed and call in manual_calls."))
        self.selected = choice
        self.flags = tuple(dict.fromkeys(f for f in invocation.options if _OPTION.fullmatch(f) and len(f) <= 64))[:8]
        # A token resembling a short-option cluster can contain an attached
        # private value. Locate options locally in the fetched public manual.
        subject = f"{invocation.program} command manual synopsis description options arguments operands"
        domains = self.live.config.allowed_domains
        query = (f"site:{domains[0]} " if domains else "") + subject
        ids = [invocation.row_id]
        receipt = self.live.call("query", QueryInput(query=query[:500], candidate_ids=ids).model_dump_json(), set(ids))
        for hit in sorted(receipt.discovery, key=lambda hit: invocation.program not in hit.url.lower())[:2]:
            fetch = self.live.call("page_fetch", PageFetchInput(url=hit.url, candidate_ids=ids).model_dump_json(), set(ids))
            if fetch.page_id is not None:
                self.page_id = fetch.page_id
                page = self.live.pages[fetch.page_id]
                self.passages = _passages(page.content, self.flags)
                return _JSON.validate_python({
                    "status": "manual_fetched", "seed": choice.seed, "call": choice.call, "program": invocation.program,
                    "option_words": list(self.flags), "page_id": fetch.page_id, "url": page.url,
                    "untrusted_manual_passages": [
                        {"number": i, "text": text} for i, text in enumerate(self.passages, 1)
                    ],
                })
        return {"status": "manual_unavailable", "reason": receipt.error or "no_usable_trusted_page"}

    def explain(self, arguments: str) -> dict[str, JsonValue]:
        pending = self.pending()
        self.explanation_attempts += 1
        explanation = ExplainCommand.model_validate_json(arguments)
        flags = [item.flag for item in explanation.flags]
        if not pending or self.page_id is None or sorted(flags) != sorted(self.flags):
            raise EvaluationError(Diagnostic(code="manual_reference", message=(
                "Explain each distinct option_words token exactly once, including unknowns."
            )))
        references: list[FlagMeaning] = []
        for item in explanation.flags:
            if (item.passage is None) != (item.meaning.strip().lower() == "unknown") or (
                item.passage is not None and item.passage > len(self.passages)
            ):
                raise EvaluationError(Diagnostic(code="manual_reference", message=(
                    "For each documented meaning cite a supplied passage number. Otherwise use 'unknown' and null."
                )))
            references.append(FlagMeaning(flag=item.flag, meaning=item.meaning,
                                          quote=self.passages[item.passage-1] if item.passage is not None else ""))
        self.explanation = DocumentedCommand(page_id=self.page_id, flags=tuple(references),
            operation=explanation.operation, operands=explanation.operands, limits=explanation.limits)
        return {"status": "explanation_recorded", "page_id": self.page_id}

    def evidence(self) -> CommandManualEvidence | None:
        if self.selected is None:
            return None
        invocation = self.calls[self.selected.seed, self.selected.call]
        return CommandManualEvidence(
            seed=self.selected.seed, call=self.selected.call, row_id=invocation.row_id, program=invocation.program,
            option_words=self.flags, explanation=self.explanation, retrieval=CaptureDocumentationEvidence(
                receipts=tuple(self.live.history), pages=tuple(self.live.pages.values()), incidents=self.live.incidents,
            ),
        )
