import select
import subprocess
from collections.abc import Iterator
from pathlib import Path

from dagster import AssetKey, DagsterInstance, asset, materialize
from rules_learning_fixture import SOURCE, ModelRequest, Step, feedback, scripted_agent
from starlette.testclient import TestClient

from codebench_pipeline.artifact_views import ArtifactDataService, ArtifactPartitions, ArtifactTable
from codebench_pipeline.config_assets import ConfigRunIOManager
from codebench_pipeline.data_api import make_dataset_api
from codebench_pipeline.dataset_artifacts import DatasetArtifactCatalog
from codebench_pipeline.rules_artifacts import RulesCaptureArtifact
from codebench_pipeline.rules_authoring import Inspection, PredicatePreview
from codebench_pipeline.rules_contracts import EvaluationInput, Fixture, Labels, NativeRule, Other, Package
from codebench_pipeline.rules_corpus import Corpus, CorpusRow, CorpusSource
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.rules_learning import capture_rules
from codebench_pipeline.rules_settings import CAPTURE_PARTITIONS

_WHEN = (
    "tree.TopLevelPipelines.exists(p,\n"
    "  p.LastStage.BodyCalls.exists(c,\n"
    "    c.Program == 'wc' && c.Redirects.exists(r, r.DefaultStdinRead)))"
)
_INSIDE = "cat notes | (wc -l < sample)"
_WRAPPER = "cat notes | (wc -l) < sample"
_PRIVATE = "capture-private-canary.txt"
_DIGEST = "a" * 64
_LABEL = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="ask")
_MISS_LABEL = Labels(category="CAT-3", risk="CAT-3.2", severity="low", action="ask")
_MASKED = "cat -n -- __codebench_file_1__"


class _CheckedClient(BashguardClient):
    def inspect(self, row: EvaluationInput, path: str) -> Inspection:
        if row.id == "simple":
            assert row.command == _MASKED
        return super().inspect(row, path)

    def preview(self, when: str, rows: tuple[EvaluationInput, ...]) -> PredicatePreview:
        assert all(_PRIVATE not in row.command for row in rows)
        return super().preview(when, rows)


def test_capture_authoring_native_http(tmp_path: Path) -> None:
    # Real pinned Bashguard, scripted model, synthetic input. Uses an OS-assigned
    # loopback port and needs no shared services or provider account.
    binary = tmp_path / "bashguard-http"
    subprocess.run(
        ["go", "build", "-mod=readonly", "-o", str(binary), "./cmd/bashguard-http"],
        cwd=Path(__file__).resolve().parents[1] / "bashguard", check=True, timeout=90,
    )
    pin = subprocess.check_output([binary, "-version"], text=True, timeout=5).strip()
    with subprocess.Popen([binary, "-listen", "127.0.0.1:0"], stdout=subprocess.PIPE, text=True) as server:
        try:
            assert server.stdout is not None
            assert select.select([server.stdout], [], [], 5)[0], "Bashguard did not bind its test port"
            address = server.stdout.readline().strip()
            assert address.startswith("127.0.0.1:")
            _capture_and_review(_CheckedClient(f"http://{address}", pin), tmp_path)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def _capture_and_review(client: BashguardClient, tmp_path: Path) -> None:
    train = Corpus(
        split="train", digest=_DIGEST,
        rows=(
            CorpusRow(id="inside", command=_INSIDE, gold=_LABEL),
            CorpusRow(id="wrapper", command=_WRAPPER, gold=_MISS_LABEL),
            CorpusRow(id="simple", command=f"cat -n -- {_PRIVATE}", gold=_MISS_LABEL),
        ),
        sources=(CorpusSource(category="CAT-3", url=SOURCE, sha256=_DIGEST),),
    )
    package = Package(
        rule=NativeRule(
            id="cat-3.capture-0001-01", scope="ast", when=_WHEN, labels=_LABEL, sources=(SOURCE,),
            rationale="Synthetic redirect-ownership test; labels are fixtures.",
        ),
        tests=(Fixture(command=_INSIDE, expected=_LABEL), Fixture(command=_WRAPPER, expected=Other())),
    )
    requests: list[ModelRequest] = []
    leaf = "tree.Statements[0].Stages[1].Body[0].Redirects[0].DefaultStdinRead"

    def steps() -> Iterator[Step]:
        yield "inspect", {"row": {"row_id": "inside"}, "path": "tree.TopLevelPipelines[0].LastStage.BodyCalls[0]"}
        call = feedback(requests[-1]).inspection
        assert call is not None and call.kind == "Call"
        assert any(
            field.name == "Redirects" and field.type == "list<analyze.LogicalNode>" and field.value == 1
            for field in call.fields
        )

        yield "preview", {"when": _WHEN, "rows": [{"row_id": "inside"}, {"row_id": "wrapper"}]}
        preview = feedback(requests[-1]).preview
        assert preview is not None and not preview.same_logical_tree
        match, miss = (row.result for row in preview.results)
        assert match is not None and match.status == "match"
        assert any(f"{read.node_path}.{read.field}" == leaf and read.value is True for read in match.reads)
        assert any(clause.path == leaf and clause.result == "true" for clause in match.clauses)
        assert miss is not None and miss.status == "no_match"
        assert any(
            read.node_path.endswith(".Body[0]") and read.field == "Redirects" and read.value == 0
            for read in miss.reads
        )
        assert any(
            clause.path is not None and clause.path.endswith(".Body[0].Redirects") and clause.result == "false"
            for clause in miss.clauses
        )

        yield "inspect", {"row": {"row_id": "simple"}, "path": "tree.Statements[0].Args[2]"}
        argument = feedback(requests[-1]).inspection
        assert argument is not None and argument.kind == "Word"
        assert _PRIVATE not in argument.model_dump_json()

        yield "inspect", {"row": {"fixture": "cat |"}}
        invalid = feedback(requests[-1]).diagnostic
        assert invalid is not None and invalid.code == "fixture_syntax"

        yield "add_rule", package
        assert feedback(requests[-1]).recorded == (package.rule.id,)
        yield "page_evaluation", {"receipt": 1}
        page = feedback(requests[-1]).page
        assert page is not None
        assert any(row.id == "simple" and row.input.command == _MASKED for row in page.rows)
        yield "finish", {"justification": "Only the inner redirect owner was covered."}

    agent = scripted_agent(steps(), requests)
    result = capture_rules(agent, train, client)
    assert result.complete and len(result.rules) == 1
    rule = result.rules[0]
    assert any(row.id == "simple" and _PRIVATE in row.input.command for row in rule.singleton.rows)
    assert all(_PRIVATE not in request.model_dump_json() for request in requests)

    artifact = RulesCaptureArtifact(
        category="CAT-3", sources_digest=_DIGEST, guide_sha256=agent.guide_sha256,
        inference_digest=_DIGEST, result=result,
    )
    table = _read_capture_artifact(artifact, tmp_path)
    assert table.page.total_rows == 1
    values = table.page.rows[0].values
    assert values["when"] == _WHEN
    assert values["bundle_sha256"] == rule.singleton.bundle_sha256
    assert values["train_matches"] == 1
    assert leaf in str(values["matching_fixture"])
    assert ".Body[0].Redirects = 0" in str(values["near_miss_fixture"])
    assert _PRIVATE not in table.model_dump_json()

    same_tree = client.preview(
        "tree.Statements[0].Program == 'cat'",
        (EvaluationInput(id="a", command="cat notes.txt"), EvaluationInput(id="b", command="cat sample.txt")),
    )
    assert same_tree.same_logical_tree
    assert all(row.result is not None and row.result.status == "match" for row in same_tree.results)


def _read_capture_artifact(artifact: RulesCaptureArtifact, home: Path) -> ArtifactTable:
    asset_key = AssetKey(["codebench", "rules_capture"])

    @asset(key=asset_key, partitions_def=CAPTURE_PARTITIONS, io_manager_key="config_run_io_manager")
    def synthetic_capture() -> RulesCaptureArtifact:
        return artifact

    dagster_home = home / "dagster"
    dagster_home.mkdir()
    origin = "http://127.0.0.1:3000"
    with DagsterInstance.local_temp(str(dagster_home)) as instance:
        instance.add_dynamic_partitions("codebench_train_categories", ["CAT-3"])
        assert materialize(
            [synthetic_capture], instance=instance, partition_key="CAT-3",
            resources={"config_run_io_manager": ConfigRunIOManager(home=str(home))},
        ).success
        service = ArtifactDataService(DatasetArtifactCatalog(home, instance))
        with TestClient(make_dataset_api(None, None, 3000, artifacts=service), base_url=origin) as client:
            discovery = client.post("/artifacts/partitions", headers={"Origin": origin}, json={
                "asset_key": asset_key.path,
            })
            assert discovery.status_code == 200
            partition, = ArtifactPartitions.model_validate_json(discovery.content).partitions
            assert partition == "CAT-3"
            response = client.post("/artifacts/data", headers={"Origin": origin}, json={
                "asset_key": asset_key.path, "partition_key": partition,
            })
            assert response.status_code == 200
            return ArtifactTable.model_validate_json(response.content)
