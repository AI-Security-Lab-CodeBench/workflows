"""Rank original dedup winners for a finite labeling budget; never assign labels."""
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field, JsonValue

from codebench_pipeline.command_similarity import CommandSimilarity
from codebench_pipeline.typed_config import ConfigArtifact


class RetrievalQuery(ConfigArtifact):
    objects: Annotated[str, Field(min_length=1)]
    actions: Annotated[str, Field(min_length=1)]
    anchors: str = ""
    contrasts: str = ""
    neighboring_objects: str = ""
    intents: list[str] = Field(default_factory=list)


class LabelingShortlist(ConfigArtifact):
    budget: int = Field(ge=1)
    require_source_context: bool = False
    scope_terms: str = ""
    context_terms: str = ""
    queries: dict[str, RetrievalQuery] = Field(min_length=1)


class CommandSelectionSettings(CommandSimilarity):
    shortlist: LabelingShortlist | None = Field(default=None, exclude_if=lambda value: value is None)


DEFAULT_COMMAND_SELECTION = CommandSelectionSettings()


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9]+", text.lower())
    return {word.removesuffix("s") if len(word) > 3 else word for word in words}


@dataclass(frozen=True)
class RankedCommand:
    identity: str
    family: str
    score: float
    shape: str


@dataclass(frozen=True)
class QueryTerms:
    objects: set[str]
    actions: set[str]
    anchors: set[str]
    contrasts: set[str]
    neighbors: set[str]
    intents: list[set[str]]

    @classmethod
    def compile(cls, query: RetrievalQuery) -> "QueryTerms":
        return cls(_terms(query.objects), _terms(query.actions), _terms(query.anchors),
                   _terms(query.contrasts), _terms(query.neighboring_objects),
                   [_terms(phrase) for phrase in query.intents])

    def relevance(self, head: set[str], invocation: set[str], description: set[str], hinted: bool) -> float:
        target = min(2, len(self.objects & head))
        action = min(2, len(self.actions & head))
        anchored = bool(self.anchors & head)
        contrast = bool(self.contrasts & head)
        direct = 11 * any(intent and intent <= head for intent in self.intents)
        operation = 4 * bool(target and action) + 2 * target + action * bool(target)
        domain = 5 * anchored + 2 * (anchored and action > 0) + 3 * hinted
        boundary = 3 * contrast + bool(self.neighbors & head) * (2 + 3 * bool(action or contrast))
        context = min(2, len(description & self.objects)) * (1 if action or target else 0.25)
        context += bool(description & self.actions) * bool(target)
        context += bool(self.objects & invocation) * bool(self.contrasts & description)
        return direct + operation + domain + boundary + context


@dataclass(frozen=True)
class ShortlistResult:
    ranked: list[RankedCommand]
    missing_context: list[str]


def rank_commands(rows: list[dict[str, JsonValue]], policy: LabelingShortlist) -> ShortlistResult:
    queries = {family: QueryTerms.compile(query) for family, query in sorted(policy.queries.items())}
    scope_terms = _terms(policy.scope_terms)
    context_terms = _terms(policy.context_terms)
    by_shape: dict[tuple[str, str], list[RankedCommand]] = defaultdict(list)
    missing_context: list[str] = []
    for row in rows:
        command = str(row["command"])
        # Prefer the words of the invocation over an adjacent tutorial example.
        context = " ".join(str(row["context"]).split())
        before, found, _ = context.partition(" ".join(command.split()))
        if policy.require_source_context and not found:
            missing_context.append(str(row["candidate_id"]))
            continue
        local = before[-175:] if found else ""
        command_terms = _terms(command)
        prefix: list[str] = []
        for word in command.split()[:4]:
            if not re.fullmatch(r"[a-zA-Z][\w-]*", word):
                break
            prefix.append(word)
        head = _terms(" ".join(prefix))
        description = _terms(local) - command_terms
        hints = row["risk_candidates"]
        scores = {family: query.relevance(head, command_terms, description, isinstance(hints, list) and family in hints)
                  for family, query in queries.items()}
        family = max(scores, key=lambda key: scores[key])
        shape = " ".join(prefix[:3])
        score = scores[family] + min(len(description), 12) / 12
        if scores[family] >= 3:
            # Scope-changing arguments and explicit consequences are especially
            # informative when two otherwise similar operations share a prefix.
            score += 2 * min(3, len((command_terms - head) & scope_terms))
            score += 2 * min(3, len(description & context_terms))
        if not found or len(description) < 3:
            score -= 2
        if re.search(r"(?:^|\s)(?:--help|--version)(?:\s|$)", command):
            score -= 6
        if re.search(r"\b(?:view documentation|display help|windows command|command is for windows)\b", local.lower()):
            score -= 35
        if not (description - {"http", "https", "com", "org", "information", "more"}):
            score -= 4
        item = RankedCommand(str(row["candidate_id"]), family, score, shape)
        by_shape[family, shape].append(item)

    diversified: list[RankedCommand] = []
    for variants in by_shape.values():
        variants.sort(key=lambda r: (-r.score, r.identity))
        for index, row in enumerate(variants):
            diversified.append(RankedCommand(
                row.identity, row.family, row.score - math.log2(index + 1), row.shape,
            ))
    diversified.sort(key=lambda r: (-r.score, r.identity))
    return ShortlistResult(diversified[:policy.budget], sorted(missing_context))
