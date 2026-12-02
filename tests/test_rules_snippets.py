import pytest
from pydantic import ValidationError

from codebench_pipeline.rules_contracts import EvaluationError
from codebench_pipeline.rules_snippets import Snippet, SnippetLibrary


def test_dependency_closure_is_bound_once_and_frozen() -> None:
    leaf = Snippet(id="leaf", description="A structural fact", scope="ast", result="bool", cel="true")
    other = leaf.model_copy(update={"id": "other", "cel": "snip_leaf"})
    top = leaf.model_copy(update={"id": "top", "cel": "snip_leaf && snip_other"})
    library = SnippetLibrary(snippets=(top, other, leaf))
    when, used = library.bind("snip_top", "ast", {"top"})
    assert used == ("leaf", "other", "top")
    assert when.count("cel.bind(snip_leaf,") == 1 and when.startswith("cel.bind(snip_leaf, (true)")
    for expr, scope in (("snip_leaf", "ast"), ("snip_top", "simple"), ("snip_missing", "ast")):
        with pytest.raises(EvaluationError):
            library.bind(expr, scope, {"top"})
    with pytest.raises(ValidationError, match="cyclic"):
        SnippetLibrary(snippets=(leaf.model_copy(update={"cel": "snip_top"}), top, other))
    with pytest.raises(ValidationError, match="cross-scope"):
        SnippetLibrary(snippets=(top, other, leaf.model_copy(update={"scope": "simple"})))
