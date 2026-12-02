"""Approved CEL expressions used by the constructor, never by discovery."""

import re
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from codebench_pipeline.rules_contracts import Diagnostic, EvaluationError
from codebench_pipeline.typed_config import ConfigArtifact

type SnippetID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]

_QUOTED = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*" """, re.VERBOSE)


def _references(cel: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"\bsnip_([a-z][a-z0-9_]*)\b", _QUOTED.sub(" ", cel)))))


class SnippetInfo(ConfigArtifact):
    id: SnippetID
    description: str = Field(min_length=1, max_length=400)
    scope: Literal["ast", "simple"]
    result: str = Field(min_length=1, max_length=120)


class Snippet(SnippetInfo):
    cel: str = Field(min_length=1, max_length=4096)


class SnippetSearch(ConfigArtifact):
    query: str = Field(min_length=1, max_length=100)


class SnippetRead(ConfigArtifact):
    id: SnippetID


class SnippetLibrary(ConfigArtifact):
    snippets: tuple[Snippet, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({s.id for s in self.snippets}) != len(self.snippets):
            raise ValueError("Duplicate snippet ID")
        for item in self.snippets:
            self._ordered((item.id,), item.scope)
        return self

    @property
    def digest(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()

    def search(self, query: str) -> list[JsonValue]:
        terms = set(re.findall(r"[\w-]+", query.lower()))
        ranked: list[tuple[int, str, Snippet]] = []
        for item in self.snippets:
            text = f"{item.id} {item.description} {item.cel}".lower()
            score = sum(term in text for term in terms)
            if score:
                ranked.append((-score, item.id, item))
        return [s.model_dump(mode="json", exclude={"cel"}) for _, _, s in sorted(ranked)[:12]]

    def get(self, name: str) -> Snippet:
        for item in self.snippets:
            if item.id == name:
                return item
        raise EvaluationError(Diagnostic(code="unknown_snippet", message="Search the registered snippet library."))

    def _ordered(self, names: tuple[str, ...], scope: str) -> tuple[Snippet, ...]:
        by_id = {s.id: s for s in self.snippets}
        result: dict[str, Snippet] = {}
        pending: set[str] = set()

        def visit(name: str) -> None:
            if name in result:
                return
            item = by_id.get(name)
            if item is None or item.scope != scope or name in pending:
                raise ValueError(f"Unknown, cross-scope or cyclic snippet dependency: {name}")
            pending.add(name)
            for child in _references(item.cel):
                visit(child)
            pending.remove(name)
            result[name] = item

        for name in names:
            visit(name)
        return tuple(result.values())

    def bind(self, expression: str, scope: str, opened: set[str]) -> tuple[str, tuple[str, ...]]:
        # Bind names, not textual macros. The runtime type-checks and guards
        # the complete expression, and the frozen bundle contains its source.
        names = _references(expression)
        for name in names:
            snippet = self.get(name)
            if name not in opened or scope != snippet.scope:
                raise EvaluationError(Diagnostic(code="snippet_scope", message="Read the snippet and use its declared scope."))
        ordered = self._ordered(names, scope)
        for snippet in reversed(ordered):
            expression = f"cel.bind(snip_{snippet.id}, ({snippet.cel}), ({expression}))"
        if len(expression.encode()) > 8192:
            raise EvaluationError(Diagnostic(code="snippet_size", message="Expanded predicate exceeds 8192 bytes."))
        return expression, tuple(s.id for s in ordered)
