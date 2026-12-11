import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import pandas as pd
import pytest
from dagster import AssetKey
from test_declared_dataset_graph import collection_fixture, fixture_spec, with_keenable_declaration

from codebench_pipeline.collection_config import SourceDeclaration
from codebench_pipeline.config_assets import CONFIG_DIRECTORY
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import frame_records
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.definitions import build_definitions
from codebench_pipeline.grounding_sources import CandidateEvidence
from codebench_pipeline.labeling_stage_settings import LabelingSources
from codebench_pipeline.repository_branch_config import AnswerDump, PostsFile, load_repository_branch
from codebench_pipeline.repository_receipts import RECEIPT_ATTR, RepositoryRun
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.stackoverflow_dump import capture_answers
from codebench_pipeline.storage import IntegrityError


@pytest.mark.parametrize("filename", ["Posts.xml", "2024.parquet"])
def test_quarterly_answer_collection(tmp_path: Path, filename: str) -> None:
    from collections import Counter

    text = (
        "<p>Résumé: inspect the local volumes.</p><pre><code>$ docker volume ls -qf dangling=true\n"
        "docker ps -a\n$ docker ps | sort\n$ docker ps \\\n-a\n</code></pre>"
        "<p>List objects: <code>aws s3 ls s3://example/&#x61;rchive</code></p>"
        "<p>The <code>docker build</code> and <code>helm install --set</code> references are incomplete.</p>"
    )
    row = dict(Id=31, ParentId="18", OwnerUserId=15, ContentLicense="CC BY-SA 4.0", PostTypeId=2, Score=6, Body=text)
    posts = [
        row, {**row, "Id": 32, "ContentLicense": "CC BY-SA 3.0", "OwnerUserId": 20},
        {**row, "Id": 33, "PostTypeId": 1}, {**row, "Id": 34, "OwnerUserId": 0},
        {**row, "Id": 35, "Score": -1}, {**row, "Id": 36, "ContentLicense": "unknown"},
        {**row, "Id": 37, "Body": "docker ps without code"},
        {**row, "Id": 38, "Body": text + "<p>password=ABCDEFGHIJKLMNOPQ</p>"},
    ]
    path = tmp_path / filename
    if filename == "Posts.xml":
        root = ElementTree.Element("posts")
        for post in posts:
            ElementTree.SubElement(root, "row", {k: str(v) for k, v in post.items()})
        ElementTree.ElementTree(root).write(path, encoding="utf-8")
    else:
        frame = pd.DataFrame(posts)
        for column in ("Body", "ParentId", "ContentLicense"):
            frame[column] = frame[column].str.encode("utf-8")
        frame.to_parquet(path, index=False)
    pin = PostsFile(name=filename, sha256=sha256(path.read_bytes()).hexdigest(), size=path.stat().st_size)
    staged = tmp_path / "stackoverflow" / pin.sha256
    staged.parent.mkdir()
    path.rename(staged)
    config = load_repository_branch(Path("business-configs/categories/cat3/collection/existing-datasets.json"))
    assert config.stackoverflow
    dump = AnswerDump(snapshot="2024-Q1", files=(pin,), minimum_score=1, parser=config.stackoverflow.parser)
    with (
        collection_fixture(fixture_spec(tmp_path)) as spec,
        dataset_instance(tmp_path) as instance,
        patch("codebench_pipeline.stackoverflow_dump._download", side_effect=AssertionError("not offline")),
    ):
        collection = spec.declared_collection
        declaration = collection.existing_datasets.declaration.model_copy(update={"stackoverflow": dump})
        collection = collection.model_copy(update={"existing_datasets": SourceDeclaration.from_declaration(declaration)})
        spec = spec.model_copy(update={"declared_collection": collection})
        search = collection.keenable_declaration
        spec = with_keenable_declaration(spec, search.model_copy(update={
            "search": search.search.model_copy(update={"enabled": False}),
        }))
        DatasetRegistry(tmp_path).register(spec)
        instance.add_dynamic_partitions("crawl_categories", [spec.rules.category_id])
        definitions = build_definitions(tmp_path)
        shortlist = AssetKey(["datasets", "deduplicated_commands"])
        ancestors = definitions.resolve_asset_graph().get_ancestor_asset_keys(shortlist, include_self=True)
        result = definitions.resolve_implicit_global_asset_job_def().execute_in_process(
            instance=instance, partition_key=spec.rules.category_id, asset_selection=list(ancestors - {CONFIG_DIRECTORY}),
        )
        assert result.success
        data = DatasetDataService(tmp_path, instance)
        documents = data.read_current(spec.dataset_id, "capture_corpus_files").value
        counts = json.loads(documents.attrs[RECEIPT_ATTR])["observations"]["answer_counts"]
        assert counts == {"answers": 7, "below_score": 1, "captured": 2, "missing_credit": 2,
                          "outside_scope": 1, "withheld": 1}
        merged = data.read_current(spec.dataset_id, "merged_command_candidates").value
        selected = data.read_current(spec.dataset_id, "deduplicated_commands").value
        rows = [r for r in frame_records(merged) if r["source_id"].startswith("dataset:stackoverflow-")]
        assert len(rows) == 4
        expected = {"docker volume ls -qf dangling=true", "aws s3 ls s3://example/archive"}
        assert {r["command"] for r in rows} == expected
        assert sorted(c for c in selected.command if c in expected) == sorted(expected)
        run = RepositoryRun(tmp_path, spec.dataset_id, result.run_id)
        sources = CandidateEvidence.from_frame(merged, run, LabelingSources.from_collection(spec.declared_collection))
        for record in rows:
            candidate = CandidateRecord.model_validate({k: record[k] for k in CandidateRecord.model_fields})
            evidence = sources.resolve(candidate)
            assert evidence.body == text.encode() and evidence.revision == pin.sha256
            proof = sources.repositories["dataset"].rows[candidate.candidate_id.split(":")[1]]
            assert proof.answer and proof.answer.question_id == 18
            assert proof.license == posts[proof.answer.answer_id - 31]["ContentLicense"]
            assert f"/users/{proof.answer.owner_id}" in proof.attribution
            assert candidate.source_url == f"https://stackoverflow.com/a/{proof.answer.answer_id}"
            with pytest.raises(IntegrityError, match="extractor replay"):
                sources.resolve(candidate.model_copy(update={"command": "docker ps"}))
        staged.write_bytes(b"x" * pin.size)
        with pytest.raises(IntegrityError, match="pin mismatch"):
            list(capture_answers(dump, run, 5000, Counter()))
