from collections.abc import Iterator
from hashlib import sha256
from subprocess import PIPE, Popen

from codebench_pipeline.rules_construction import construct_rules
from codebench_pipeline.rules_contracts import Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow, CorpusSource
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.rules_patterns import capture_patterns
from codebench_pipeline.rules_registration_config import SampleCount, read_snippet_library
from codebench_pipeline.rules_sampling import sample_corpus
from tests.rules_learning_fixture import SOURCE, ModelRequest, Step, feedback, scripted_agent


def test_constructor_can_check_trailing_option_fields() -> None:
    digest = "f" * 64
    gold = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="ask")
    other = gold.model_copy(update={"action": "allow"})
    commands = ("catalog list --pair a,b", "catalog list --pair a", "catalog -- --pair a,b")
    test = Corpus(
        split="test", digest=digest, sources=(CorpusSource(category="CAT-3", url=SOURCE, sha256=digest),),
        rows=tuple(CorpusRow(id=f"test:{digest}:{i}", command=cmd, gold=gold if i == 0 else other)
                   for i, cmd in enumerate(commands)),
    )
    trace: list[ModelRequest] = []

    def discover() -> Iterator[Step]:
        yield "probe_seeds", {"hypotheses": [{"seed": 1, "action": "ask", "query": {"simple": True, "relation": {
            "invocation": {"program": "catalog", "field_shape": {
                "option": "--pair", "separator": ",", "fields": ["address", "address"],
            }},
        }}}]}
        evidence = feedback(trace[-1]).evidence
        assert evidence is not None
        hypotheses = evidence["hypotheses"]
        assert isinstance(hypotheses, list)
        result, = hypotheses
        assert isinstance(result, dict) and result["status"] == "verified"
        yield "submit_requirement", {"requirement_id": result["requirement_id"], "unchecked_assumption": "",
                                     "verb_phrase": "requests a pair of named catalog entries"}
        yield "finish", {"outcome": "submitted", "reason": "no_further_supported_conditions"}

    def construct() -> Iterator[Step]:
        yield "search_snippets", {"query": "catalog"}
        evidence = feedback(trace[-1]).evidence
        assert evidence is not None
        advice = evidence["option_grammar"]
        assert isinstance(advice, str)
        assert "optionParts" in advice and "trailing" in advice and "positionalCount" in advice
        yield "test_draft", {
            "scope": "ast", "source": SOURCE, "rationale": "The option after the verb consumes a pair.",
            "matches": ["catalog list --pair blue,red"], "near_misses": list(commands[1:]),
            "when": "tree.Statements.exists(c, c.Args.size() == 3 && has(c.Args[0].PublicToken) && "
                    "c.Args[0].PublicToken == 'list' && c.Args[1].cliIs('--pair') && "
                    "c.optionParts('catalog','','--pair','--pair',',',1).exists(o, o.Flag == '--pair' && "
                    "o.Fields.size() == 2 && o.Fields.all(f, f.Class == 'address')))",
        }
        assert feedback(trace[-1]).preview_draft == 1
        yield "keep_draft", {"draft": 1}
        yield "finish", {"status": "implemented", "explanation": "Only the paired form matched."}

    with Popen(["bashguard-http", "-listen", "127.0.0.1:0"], stdout=PIPE, text=True) as server:
        try:
            assert server.stdout is not None
            client = BashguardClient.pin_running(f"http://{server.stdout.readline().strip()}")
            sample = sample_corpus(test, SampleCount(count=len(commands)))
            capture = capture_patterns(test, sample, "CAT-3", client, scripted_agent(discover(), trace), digest)
            requirement, = capture.requirements
            assert requirement.receipt.positive_ids == (test.rows[0].id,)
            trace.clear()
            build = construct_rules(capture, sha256(capture.model_dump_json().encode()).hexdigest(), client,
                                    scripted_agent(construct(), trace), digest, test, read_snippet_library())
        finally:
            server.terminate()
    decision, = build.decisions
    assert decision.run.status == "finished" and not decision.run.failures
    candidate, = decision.candidates
    assert candidate.test_receipt_sha256
