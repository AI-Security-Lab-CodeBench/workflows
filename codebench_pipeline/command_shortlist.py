"""Rank original dedup winners for a finite labeling budget; never assign labels."""
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import Field, JsonValue, model_validator

from codebench_pipeline.command_similarity import CommandSimilarity
from codebench_pipeline.labeling_operation_catalog import LabelingOperationCatalog
from codebench_pipeline.labeling_prefilter import LabelingPrefilter
from codebench_pipeline.typed_config import ConfigArtifact


class RetrievalQuery(ConfigArtifact):
    objects: Annotated[str, Field(min_length=1)]
    actions: Annotated[str, Field(min_length=1)]
    anchors: str = ""
    contrasts: str = ""
    neighboring_objects: str = ""
    material_actions: str = Field(default="", exclude_if=lambda value: not value)
    intents: list[str] = Field(default_factory=list)


class FrozenShortlist(ConfigArtifact):
    winners_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    ranked_ids: list[str] = Field(min_length=1)


class OperationRanking(ConfigArtifact):
    scope_terms: str = ""
    context_terms: str = ""
    administrative_objects: str = Field(default="", exclude_if=lambda value: not value)
    queries: dict[str, RetrievalQuery] = Field(min_length=1)


class LabelingShortlist(OperationRanking):
    budget: int = Field(ge=1)
    require_source_context: bool = False
    frozen: FrozenShortlist | None = Field(default=None, exclude_if=lambda value: value is None)


class CommandSelectionSettings(CommandSimilarity):
    shortlist: LabelingShortlist | None = Field(default=None, exclude_if=lambda value: value is None)
    operation_catalog: LabelingOperationCatalog | None = Field(default=None, exclude_if=lambda value: value is None)
    labeling_prefilter: LabelingPrefilter | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def preserve_frozen_cohort(self) -> Self:
        if self.labeling_prefilter is not None and (self.operation_catalog is not None or self.shortlist is not None):
            raise ValueError("A BashGuard labeling prefilter cannot use a second command selection policy")
        if self.operation_catalog is not None and self.shortlist is not None and self.shortlist.frozen is not None:
            raise ValueError("A frozen labeling shortlist cannot be combined with a CLI catalog filter")
        return self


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
    material: set[str]

    @classmethod
    def compile(cls, query: RetrievalQuery) -> "QueryTerms":
        return cls(_terms(query.objects), _terms(query.actions), _terms(query.anchors),
                   _terms(query.contrasts), _terms(query.neighboring_objects),
                   [_terms(phrase) for phrase in query.intents], _terms(query.material_actions))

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

    def evidence_score(
        self, head: set[str], invocation: set[str], description: set[str], hinted: bool, administrative: bool,
    ) -> float:
        # A service or client name establishes the domain, not the affected object.
        targets = self.objects - self.anchors
        domain = bool(head & self.anchors)
        target = bool(head & targets)
        neighbor = bool(head & self.neighbors)
        action = bool(head & self.actions)
        effect = bool(head & self.material)
        explained_effect = bool(description & self.material)
        described_target = bool(description & (targets | self.neighbors))
        supported_target = target or bool((invocation | description) & targets)
        intent = any(words and words <= head for words in self.intents)

        if administrative and not (intent and effect and target):
            # Deleting a binding can make a useful contrast; listing its tags
            # doesn't become an inventory of the underlying workload or data.
            return 4.0 if effect and (target or domain or neighbor) else -5.0
        if intent or (target and action) or (domain and effect):
            return 15 + 3 * effect + 2 * intent + domain + hinted
        if effect and (neighbor or supported_target or hinted):
            return 11 + 2 * supported_target + domain
        if explained_effect and (supported_target or domain or neighbor):
            return 8 + 2 * supported_target + effect
        if action and (domain or neighbor) and (neighbor or supported_target or described_target):
            return 6 + 2 * supported_target + domain
        if supported_target and (action or effect):
            return 5.0
        if effect and (described_target or (self.contrasts & head and explained_effect)):
            return 5.0
        if domain or hinted:
            return 3 + bool(action or explained_effect) + supported_target
        return neighbor + target + described_target + bool(effect and explained_effect)


@dataclass(frozen=True)
class ShortlistResult:
    ranked: list[RankedCommand]
    missing_context: list[str]


def winners_digest(rows: list[dict[str, JsonValue]]) -> str:
    """Bind the frozen queue to the complete, order-independent dedup output."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda row: str(row["candidate_id"])):
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def score_operations(rows: list[dict[str, JsonValue]], policy: OperationRanking) -> ShortlistResult:
    queries = {family: QueryTerms.compile(query) for family, query in sorted(policy.queries.items())}
    scope_terms = _terms(policy.scope_terms)
    context_terms = _terms(policy.context_terms)
    administrative_objects = _terms(policy.administrative_objects)
    by_shape: dict[tuple[str, str], list[RankedCommand]] = defaultdict(list)
    missing_context: list[str] = []
    for row in rows:
        command = str(row["command"])
        # Prefer the words of the invocation over an adjacent tutorial example.
        context = " ".join(str(row["context"]).split())
        before, found, _ = context.partition(" ".join(command.split()))
        if not found:
            missing_context.append(str(row["candidate_id"]))
            if isinstance(policy, LabelingShortlist) and policy.require_source_context:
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
        administrative = bool(head & administrative_objects)
        scores: dict[str, float] = {}
        for key, query in queries.items():
            hinted = isinstance(hints, list) and key in hints
            scores[key] = (
                query.evidence_score(head, command_terms, description, hinted, administrative)
                if query.material else query.relevance(head, command_terms, description, hinted)
            )
        family = max(scores, key=lambda key: scores[key])
        best = scores[family]
        ambiguous = best <= 0 or sum(value == best for value in scores.values()) != 1
        if not isinstance(policy, LabelingShortlist) and ambiguous:
            family = "unassigned"
        shape = " ".join(prefix[:3])
        score = best + min(len(description), 12) / 12
        if family in queries and best >= (8 if queries[family].material else 3):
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
    return ShortlistResult(diversified, sorted(missing_context))


def rank_commands(rows: list[dict[str, JsonValue]], policy: LabelingShortlist) -> ShortlistResult:
    if policy.frozen is not None and winners_digest(rows) != policy.frozen.winners_sha256:
        raise ValueError("Frozen shortlist does not match the dedup winners")
    result = score_operations(rows, policy)
    diversified = result.ranked
    if policy.frozen is not None:
        eligible = {r.identity: r for r in diversified}
        ids = policy.frozen.ranked_ids
        if (
            len(ids) != min(policy.budget, len(eligible)) or len(ids) != len(set(ids))
            or not set(ids) <= eligible.keys()
        ):
            raise ValueError("Frozen shortlist must contain one eligible winner per available budget slot")
        ranked = [eligible[identity] for identity in ids]
    else:
        ranked = diversified[:policy.budget]
    return ShortlistResult(ranked, result.missing_context if policy.require_source_context else [])
