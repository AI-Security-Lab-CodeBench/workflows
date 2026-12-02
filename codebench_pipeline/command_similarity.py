from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Final

from pydantic import Field

from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact

SIMILARITY_REVISION: Final = "masked-command-complete-link-v4"


class CommandSimilarity(ConfigArtifact):
    max_commands_per_similarity_group: int = Field(default=3, ge=1, le=50)
    maximum_distance: float = Field(default=0.34, ge=0, le=1, allow_inf_nan=False)


DEFAULT_COMMAND_SIMILARITY: Final = CommandSimilarity()


@dataclass(frozen=True, slots=True)
class ComparisonCommand:
    id: str
    masked_command: str
    # Only commands with a proven simple invocation can compare across distinct forms.
    simple_program: str | None = None
    source_weight: float = 0.0
    masked_words: tuple[str, ...] = ()

    @property
    def rank(self) -> tuple[float, str]:
        return -self.source_weight, self.id


@dataclass(frozen=True, slots=True)
class SimilarityGroup:
    member_ids: tuple[str, ...]
    selected_ids: tuple[str, ...]


type _Tokens = tuple[str, ...]


def _distance(left: _Tokens, right: _Tokens) -> float:
    if left == right:
        return 0.0
    total = max(len(left), len(right))
    start = 0
    stop = min(len(left), len(right))
    while start < stop and left[start] == right[start]:
        start += 1
    end = 0
    while end < stop - start and left[-end - 1] == right[-end - 1]:
        end += 1
    left = left[start:len(left) - end]
    right = right[start:len(right) - end]
    previous = list(range(len(right) + 1))
    for index, left_token in enumerate(left, 1):
        current = [index]
        for column, right_token in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (left_token != right_token)))
        previous = current
    return previous[-1] / total


def _representatives(
    forms: dict[_Tokens, list[ComparisonCommand]], limit: int, distance: Callable[[_Tokens, _Tokens], float],
) -> tuple[str, ...]:
    ranked = sorted(forms, key=lambda form: forms[form][0].rank)
    if limit == 1 or len(ranked) == 1:
        return (forms[ranked[0]][0].id,)
    first, second = max(combinations(ranked, 2), key=lambda pair: distance(*pair))
    selected = [first, second]
    pending = {form: min(distance(form, first), distance(form, second))
               for form in ranked if form not in selected}
    while pending and len(selected) < limit:
        next_form = max(pending, key=pending.__getitem__)
        selected.append(next_form)
        del pending[next_form]
        for form, nearest in pending.items():
            pending[form] = min(nearest, distance(form, next_form))
    return tuple(forms[form][0].id for form in selected)


def command_similarity_groups(
    commands: Iterable[ComparisonCommand], settings: CommandSimilarity = DEFAULT_COMMAND_SIMILARITY,
) -> tuple[SimilarityGroup, ...]:
    buckets: dict[tuple[str, str], dict[_Tokens, list[ComparisonCommand]]] = defaultdict(dict)
    ids: set[str] = set()
    for command in sorted(commands, key=lambda row: row.rank):
        if command.id in ids:
            raise IntegrityError("Command comparison requires unique original IDs")
        ids.add(command.id)
        if not command.masked_command:
            bucket, key = ("unavailable", command.id), ()
        elif command.simple_program and command.masked_words:
            bucket = ("simple", command.simple_program)
            key = command.masked_words
        else:
            bucket, key = ("exact", command.masked_command), (command.masked_command,)
        buckets[bucket].setdefault(key, []).append(command)

    result: list[SimilarityGroup] = []
    for forms in buckets.values():
        cached = lru_cache(maxsize=16384)(_distance)

        def distance(first: _Tokens, second: _Tokens) -> float:
            return cached(first, second) if first <= second else cached(second, first)

        clusters: list[dict[_Tokens, list[ComparisonCommand]]] = []
        for form, members in sorted(forms.items()):
            for cluster in clusters:
                # Complete link: a chain of near neighbors cannot bridge distant forms.
                if all(distance(form, member) <= settings.maximum_distance for member in cluster):
                    cluster[form] = members
                    break
            else:
                clusters.append({form: members})
        for cluster in clusters:
            selected = _representatives(cluster, settings.max_commands_per_similarity_group, distance)
            members = tuple(sorted(row.id for form in cluster.values() for row in form))
            result.append(SimilarityGroup(members, selected))
    return tuple(sorted(result, key=lambda group: group.member_ids[0]))
