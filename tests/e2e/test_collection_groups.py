import json
from hashlib import sha256
from pathlib import Path
from typing import Final
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
import pytest
from dagster import AssetKey, AssetRecordsFilter, DagsterInstance, Definitions, ExecuteInProcessResult
from keenable_mcp_fixture import SNIPPET, keenable_mcp_fixture
from test_dataset_rules import make_rules
from test_declared_dataset_graph import (
    collection_fixture,
    fixture_spec,
    with_keenable_declaration,
)
from test_keenable import PLAN
from test_keenable_snippets import model_reply

from codebench_pipeline.collection_config import KeenableSnippetDeclaration
from codebench_pipeline.artifact_views import ArtifactKey, ArtifactQuery, ArtifactJSON
from codebench_pipeline.config_assets import CONFIG_DIRECTORY
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import frame_records
from codebench_pipeline.dataset_collection_binding import FINALIZATION_BINDING, authorize_finalization_output
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.definitions import build_definitions
from codebench_pipeline.human_review import HumanReviewError
from codebench_pipeline.keenable_inspection import INSPECTIONS, AuthoredInspection
from codebench_pipeline.keenable_policy import KeenableSnippetSettings
from codebench_pipeline.keenable_snippets import SnippetCollectionReceipt
from codebench_pipeline.keenable_tables import PROVIDER_RECEIPT
from codebench_pipeline.keenable_transport import DirectResponse, Request
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.source_evidence import SOURCE_RECEIPT
from codebench_pipeline.stage_configuration import DeclaredGlobalConfig
from codebench_pipeline.storage import IntegrityError

MERGE_KEY: Final = AssetKey(["datasets", "merged_command_candidates"])


def test_publisher_reference_examples_replay_exact_source_spans(tmp_path: Path) -> None:
    from codebench_pipeline.repository_branch_config import load_repository_branch
    from codebench_pipeline.repository_etl import authorize_adapter, repository_rows, source_span
    from codebench_pipeline.source_transform_contract import TransformContext

    declaration = load_repository_branch(Path("business-configs/categories/cat3/collection/documentation-crawl.json"))
    origins = {origin.origin_id: origin.runtime() for origin in declaration.origins}
    for name, text, expected in (
        ("minio-docs", "Café\n.. code-block:: shell\n   :class: example\n\n   mc ls test/archive\n\nEnd.\n   mc ls ignored\n", "mc ls test/archive"),
        ("fly-docs", "<!--\n```sh\nfly deploy ignored\n```\n-->\n```console\n$ fly releases\nfly deploy output\n```\n", "fly releases"),
    ):
        origin = origins[name]
        assert origin.scope == "reference_files"
        context = TransformContext("fixture", "https://example.test/guide", sha256(text.encode()).hexdigest(),
                                   json.loads(origin.transform.options_json))
        adapter = authorize_adapter(origin.transform)
        row, = repository_rows(text, adapter, context)
        span = source_span(text, row.source_position)
        assert row.command == expected == text.encode()[span.byte_start:span.byte_end].decode()
        assert tuple(repository_rows(text, adapter, context)) == (row,)


def test_crawl_partition_identity(tmp_path: Path) -> None:
    registry = DatasetRegistry(tmp_path)
    original = fixture_spec(tmp_path)
    other = original.model_copy(update={"dataset_id": "other", "rules": make_rules("CAT-4"), "config_directory": None})
    for spec in (original, other):
        registry.register(spec)
        refresh_registered_configuration(spec.dataset_id, tmp_path)
    with pytest.raises(IntegrityError, match="already has an active registration"):
        registry.register(original.model_copy(update={"dataset_id": "duplicate"}))
    with dataset_instance(tmp_path) as instance:
        instance.add_dynamic_partitions("dataset_builds", ["obsolete"])
        graph = build_definitions(tmp_path).resolve_asset_graph()
        for key in graph.get_all_asset_keys():
            node = graph.get(key)
            if node.group_name.startswith("test_dataset_crawl"):
                assert node.partitions_def is not None
                assert set(node.partitions_def.get_partition_keys(dynamic_partitions_store=instance)) == {"CAT-3", "CAT-4"}
        viewer = DatasetDataService(tmp_path, instance).artifacts
        key = ("datasets", "category_rules")
        assert viewer.partitions(ArtifactKey(asset_key=key)).partitions == ("CAT-3", "CAT-4")
        for category in ("CAT-3", "CAT-4"):
            result = viewer.query(ArtifactQuery(asset_key=key, partition_key=category))
            assert isinstance(result, ArtifactJSON) and result.value["category_id"] == category


def materialize_collection_outputs(
    definitions: Definitions, instance: DagsterInstance, partition: str
) -> ExecuteInProcessResult:
    ancestors = definitions.resolve_asset_graph().get_ancestor_asset_keys(MERGE_KEY, include_self=True)
    return definitions.resolve_job_def("prepare_dataset").execute_in_process(
        instance=instance,
        partition_key=partition,
        asset_selection=list(ancestors - {CONFIG_DIRECTORY}),
    )


def test_merge_consumes_and_authorizes_all_three_collection_group_outputs(tmp_path: Path) -> None:
    seed = AuthoredInspection(
        id="terraform_preview",
        instruction="Find a bare Terraform preview.",
        risk_id="CAT-3.1",
        severity="low",
    )
    with (
        collection_fixture(fixture_spec(tmp_path)) as spec,
        dataset_instance(tmp_path) as instance,
        keenable_mcp_fixture(session_metadata=True) as queries,
        patch(
            "codebench_pipeline.keenable_decisions.guarded_complete",
            side_effect=[
                model_reply({"action": "query", "seed": seed.id, "context": "unscheduled update"}),
                model_reply({"action": "query", "seed": seed.id, "context": "proposed changes"}),
            ],
        ),
    ):
        spec = with_keenable_declaration(
            spec,
            KeenableSnippetDeclaration(
                schema_version="4", dataset_id=spec.dataset_id, search=KeenableSnippetSettings(seeds=(seed,))
            ),
        )
        DatasetRegistry(tmp_path).register(spec)
        instance.add_dynamic_partitions("crawl_categories", [spec.rules.category_id])
        ledger = LabelingRuntime.for_home(tmp_path).keenable_admission.directory
        ledger.mkdir()
        ledger_state = ledger / f"{sha256(b'key:fixture-key').hexdigest()}.json"
        prior_boot = json.dumps({
            "version": 2, "boot_id": str(uuid4()), "starts": [1], "resume_at": 0, "pending": [],
        })
        ledger_state.write_text(prior_boot, encoding="utf-8")

        definitions = build_definitions(tmp_path)
        run = materialize_collection_outputs(definitions, instance, spec.rules.category_id)
        assert run.success
        assert queries == [f"{seed.inspection.query} Focus: proposed changes."]
        (archive,) = ledger.glob("*.archive")
        assert archive.read_text(encoding="utf-8") == prior_boot
        assert ledger_state.read_text(encoding="utf-8") != prior_boot

        data = DatasetDataService(tmp_path, instance)
        merged = data.read_current(spec.dataset_id, "merged_command_candidates")
        assert merged.publication_state is None
        assert isinstance(merged.value, pd.DataFrame)
        merged_rows = frame_records(merged.value)
        assert len(merged_rows) == 3
        rows_by_id = {str(row["candidate_id"]): row for row in merged_rows}
        for branch, stage, command, weight in (
            ("dataset", "command_candidates", "docker compose ps --all", 0.62),
            ("documentation", "documentation/command_candidates", "docker ps --all", 0.9),
            ("keenable", "keenable/command_candidates", "terraform plan", 0.24),
        ):
            output = data.read_current(spec.dataset_id, stage)
            assert isinstance(output.value, pd.DataFrame)
            (original,) = frame_records(output.value)
            assert original["command"] == command
            if branch == "keenable":
                assert original["source_url"] == PLAN
                assert original["context"] == "Preview the changes:"
                raw = output.value.attrs[PROVIDER_RECEIPT]
                receipt = SnippetCollectionReceipt.model_validate_json(raw)
                evidence = receipt.candidates[str(original["candidate_id"])]
                assert (evidence.source_type, evidence.url, evidence.license) == (
                    "web_page",
                    PLAN,
                    "keenable",
                )
                assert receipt.read_body(evidence.body_sha256) == SNIPPET.encode()
                branch_evidence = merged.value.attrs["branch_metadata"][branch]
                assert branch_evidence[PROVIDER_RECEIPT] == raw
                assert branch_evidence[SOURCE_RECEIPT] == output.value.attrs[SOURCE_RECEIPT]
                storage = DataFrameIOManager.from_environment(spec.storage)
                assert storage.read_evidence(branch_evidence[SOURCE_RECEIPT]["key"]) == raw.encode()
            identifier = f"{branch}:{original['candidate_id']}"
            assert rows_by_id[identifier] == {
                **original,
                "candidate_id": identifier,
                "source_id": f"{branch}:{original['source_id']}",
                "source_weight": weight,
            }
            assert merged.value.attrs[FINALIZATION_BINDING][branch] == {
                "state": "configured",
                "digest": output.reference.digest,
            }

        authorize_finalization_output(
            DataFrameIOManager.from_environment(spec.storage, review_home=str(tmp_path)),
            instance,
            DeclaredGlobalConfig.from_spec(data.specification(spec.dataset_id)),
            merged.value,
            complete=True,
        )


def test_configured_empty_keenable_merges_but_failed_replacement_cannot_reuse_it(tmp_path: Path) -> None:
    with collection_fixture(fixture_spec(tmp_path)) as spec, dataset_instance(tmp_path) as instance:
        registry = DatasetRegistry(tmp_path)
        registry.register(spec)
        instance.add_dynamic_partitions("crawl_categories", [spec.rules.category_id])
        definitions = build_definitions(tmp_path)

        with keenable_mcp_fixture(empty=True) as queries:
            healthy = materialize_collection_outputs(definitions, instance, spec.rules.category_id)
        assert queries == [INSPECTIONS["terraform_preview"].query]
        assert healthy.success
        data = DatasetDataService(tmp_path, instance)
        output = data.read_current(spec.dataset_id, "keenable/command_candidates")
        assert output.publication_state is None
        assert isinstance(output.value, pd.DataFrame)
        assert output.value.empty
        merged = data.read_current(spec.dataset_id, "merged_command_candidates")
        assert isinstance(merged.value, pd.DataFrame)
        assert sorted(str(row["command"]) for row in frame_records(merged.value)) == [
            "docker compose ps --all",
            "docker ps --all",
        ]
        assert merged.publication_state is None
        assert merged.value.attrs[FINALIZATION_BINDING]["keenable"] == {
            "state": "configured",
            "digest": output.reference.digest,
        }
        listing = AssetRecordsFilter(asset_key=MERGE_KEY, asset_partitions=[spec.rules.category_id])
        (previous_merge,) = instance.fetch_materializations(listing, limit=1).records

        assert spec.declared_collection is not None
        declaration = spec.declared_collection.keenable_declaration
        assert isinstance(declaration, KeenableSnippetDeclaration)
        broken = declaration.model_copy(
            update={"search": declaration.search.model_copy(update={"seeds": ("docker_inventory",)})}
        )
        registry.register(with_keenable_declaration(spec, broken))
        with keenable_mcp_fixture(failed=True):
            failed = definitions.resolve_job_def("build_keenable").execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, raise_on_error=False
            )
        assert not failed.success
        (failure,) = failed.get_step_failure_events()
        assert failure.step_key == "datasets__keenable__command_candidates"
        assert failure.step_failure_data is not None
        error = failure.step_failure_data.error
        assert error is not None
        assert "provider_search_failed" in error.to_string()

        merge_job = definitions.get_implicit_global_asset_job_def()
        with pytest.raises(HumanReviewError, match="keenable acquisition receipt binding changed"):
            merge_job.execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, asset_selection=[MERGE_KEY]
            )
        (latest_merge,) = instance.fetch_materializations(listing, limit=1).records
        assert latest_merge.storage_id == previous_merge.storage_id


def test_archive_search_fetch_merge_replays_attributed_example_bytes(tmp_path: Path) -> None:
    base = "https://riptutorial.com/docker/example"
    first, missing, overflow = (f"{base}/{i}/fixture" for i in (31, 32, 33))
    urls = ("https://stackoverflow.com/questions/999/fixture", first, first + "#example", missing, overflow)
    html = (
        '<div class="body-article"><h2 id="example">Example</h2><p>Résumé: inspect usage.</p>'
        '<pre><code>$ docker system df -v\nTYPE TOTAL\ndocker ps -a\n$ docker system prune\n'
        '$ docker ps -q | sort\n$ docker ps is an example\n$ docker ps \\\n'
        'docker images\n</code></pre><h2>Other views</h2><ul>'
        '<li>List just IDs: <code>➜  ~ docker ps -aq</code>.</li></ul></div>'
        '<div class="site-footer-copyright"><div>'
        '<a href="https://archive.org/details/documentation-dump.7z">Stack Overflow Documentation</a>'
        '<a href="/contributor?exampleId=31">contributors</a>'
        '<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a></div></div>'
    ).encode()
    requests: list[str] = []

    def origin(request: Request) -> DirectResponse:
        assert request.payload is None and not request.credential
        requests.append(request.url)
        assert request.url in {first, missing}
        return DirectResponse(html, "192.0.2.1")

    with (
        collection_fixture(fixture_spec(tmp_path)) as spec,
        dataset_instance(tmp_path) as instance,
        keenable_mcp_fixture(archive_urls=urls) as queries,
        patch("codebench_pipeline.keenable_archive.request_direct", side_effect=origin),
    ):
        search = KeenableSnippetSettings(seeds=("docker_inventory",), archive_pages_per_search=2)
        declaration = KeenableSnippetDeclaration(schema_version="4", dataset_id=spec.dataset_id, search=search)
        spec = with_keenable_declaration(spec, declaration)
        DatasetRegistry(tmp_path).register(spec)
        instance.add_dynamic_partitions("crawl_categories", [spec.rules.category_id])
        definitions = build_definitions(tmp_path)
        shortlist = AssetKey(["datasets", "deduplicated_commands"])
        ancestors = definitions.resolve_asset_graph().get_ancestor_asset_keys(shortlist, include_self=True)
        assert definitions.resolve_implicit_global_asset_job_def().execute_in_process(
            instance=instance, partition_key=spec.rules.category_id, asset_selection=list(ancestors - {CONFIG_DIRECTORY}),
        ).success
        assert len(queries) == 1 and requests == [first, missing]
        data = DatasetDataService(tmp_path, instance)
        merged = data.read_current(spec.dataset_id, "merged_command_candidates").value
        assert isinstance(merged, pd.DataFrame)
        rows = merged[merged["source_url"] == first]
        assert list(rows.command) == ["docker system df -v", "docker ps -aq"]
        filtered = data.read_current(spec.dataset_id, "filtered_commands").value
        selected = data.read_current(spec.dataset_id, "deduplicated_commands").value
        assert isinstance(filtered, pd.DataFrame) and isinstance(selected, pd.DataFrame)
        assert set(rows.command) <= set(filtered.command) and "docker system df -v" in set(selected.command)
        receipt = SnippetCollectionReceipt.model_validate_json(merged.attrs["branch_metadata"]["keenable"][PROVIDER_RECEIPT])
        assert [hit.outcome for hit in receipt.searches[0].hits] == [
            "outside_archive", "extracted", "extracted", "missing_attribution", "fetch_budget",
        ]
        feedback = receipt.searches[0].feedback
        assert feedback and (feedback.new_commands, feedback.origin_fetches) == (2, 2)
        for candidate in receipt.candidates.values():
            credit = candidate.archive
            assert candidate.description == (
                "Résumé: inspect usage." if candidate.command == "docker system df -v" else "List just IDs: ➜ ~ docker ps -aq."
            )
            assert credit and credit.contributors == "https://riptutorial.com/contributor?exampleId=31"
            assert candidate.license == "CC-BY-SA-3.0" and credit.page_sha256 == sha256(html).hexdigest()
            block = receipt.read_body(candidate.body_sha256)
            assert block == html[credit.block_byte_start:credit.block_byte_start + len(block)]
            assert block[candidate.start:candidate.end] == candidate.command.encode()


def test_disabled_keenable_replaces_prior_candidates_without_provider_calls(tmp_path: Path) -> None:
    with collection_fixture(fixture_spec(tmp_path)) as spec, dataset_instance(tmp_path) as instance:
        registry = DatasetRegistry(tmp_path)
        registry.register(spec)
        instance.add_dynamic_partitions("crawl_categories", [spec.rules.category_id])
        definitions = build_definitions(tmp_path)
        with keenable_mcp_fixture() as queries:
            assert materialize_collection_outputs(definitions, instance, spec.rules.category_id).success
        assert queries == [INSPECTIONS["terraform_preview"].query]

        data = DatasetDataService(tmp_path, instance)
        previous = data.read_current(spec.dataset_id, "keenable/command_candidates")
        assert isinstance(previous.value, pd.DataFrame) and len(previous.value) == 1
        assert spec.declared_collection is not None
        declaration = spec.declared_collection.keenable_declaration
        assert isinstance(declaration, KeenableSnippetDeclaration)
        seed = AuthoredInspection(
            id="terraform_preview",
            instruction="Find a bare Terraform preview.",
            risk_id="CAT-3.1",
            severity="low",
        )
        search = declaration.search.model_copy(update={"enabled": False, "seeds": (seed,)})
        disabled = with_keenable_declaration(spec, declaration.model_copy(update={"search": search}))
        registry.register(disabled)
        assert DeclaredGlobalConfig.from_spec(disabled).project_keenable_candidates(disabled.rules).inference is None

        with (
            patch("codebench_pipeline.declared_source_assets.DiscoveryModel") as model,
            patch("codebench_pipeline.declared_source_assets.KeenableCredentials.bind") as credentials,
            keenable_mcp_fixture(failed=True) as blocked_queries,
        ):
            assert materialize_collection_outputs(definitions, instance, spec.rules.category_id).success
        model.assert_not_called()
        credentials.assert_not_called()
        assert blocked_queries == []

        output = data.read_current(spec.dataset_id, "keenable/command_candidates")
        assert output.reference.digest != previous.reference.digest
        assert isinstance(output.value, pd.DataFrame) and output.value.empty
        receipt = SnippetCollectionReceipt.model_validate_json(output.value.attrs[PROVIDER_RECEIPT])
        assert receipt.stop == "disabled"
        assert receipt.settings_sha256 == sha256(search.model_dump_json().encode()).hexdigest()
        assert not receipt.searches and not receipt.snippets and not receipt.candidates
        merged = data.read_current(spec.dataset_id, "merged_command_candidates")
        assert isinstance(merged.value, pd.DataFrame)
        assert set(merged.value["command"]) == {"docker compose ps --all", "docker ps --all"}
        assert merged.value.attrs[FINALIZATION_BINDING]["keenable"] == {
            "state": "configured", "digest": output.reference.digest,
        }
