from itertools import permutations

from codebench_pipeline.command_similarity import (
    CommandSimilarity,
    ComparisonCommand,
    SimilarityGroup,
    command_similarity_groups,
)


def form(identity: str, words: str, weight: float = 0.0) -> ComparisonCommand:
    tokens = tuple(words.split())
    return ComparisonCommand(identity, words, tokens[0], weight, tokens)


def test_farthest_pair_then_maximize_distance_from_its_nearest_member() -> None:
    # These four masked forms have pairwise edit distance 1/5 or 2/5.
    # a/d is a diameter; b/c are tied for the next slot and source rank picks c.
    rows = (
        form("a", "cat -n -b X X", 0.9),
        form("b", "cat -n -v X X", 0.3),
        form("c", "cat -e -b X X", 0.5),
        form("d", "cat -e -v X X", 0.8),
        form("a-copy", "cat -n -b X X", 0.1),
    )
    settings = CommandSimilarity(maximum_distance=0.4)
    expected = SimilarityGroup(("a", "a-copy", "b", "c", "d"), ("a", "d", "c"))
    assert all(command_similarity_groups(order, settings) == (expected,) for order in permutations(rows))
    for limit, selected in ((1, ("a",)), (2, ("a", "d")), (4, ("a", "d", "c", "b"))):
        limited = settings.model_copy(update={"max_commands_per_similarity_group": limit})
        assert command_similarity_groups(rows, limited)[0].selected_ids == selected


def test_similarity_is_complete_link_and_does_not_combine_other_operations_or_missing_masks() -> None:
    rows = (
        form("a", "cat X"),
        form("b", "cat -n X"),
        form("c", "cat -n -b X"),
        form("d", "wc X"),
        ComparisonCommand("e", ""),
        ComparisonCommand("f", ""),
    )
    assert tuple(group.member_ids for group in command_similarity_groups(rows)) == (
        ("a",), ("b", "c"), ("d",), ("e",), ("f",),
    )
