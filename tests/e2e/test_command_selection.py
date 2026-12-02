from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dagster import AssetKey
from dagster._core.definitions.data_version import extract_data_version_from_entry
from guarded_labeling_fixture import LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import request_parts
from test_repository import RepositoryFixture, repository_branch_fixture, repository_config_fixture

from codebench_pipeline.artifact_views import ArtifactKey, ArtifactQuery, ArtifactTable
from codebench_pipeline.bashguard_audit import BashGuardAnalyzer
from codebench_pipeline.collection_config import SourceDeclaration
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable
from codebench_pipeline.command_similarity import DEFAULT_COMMAND_SIMILARITY, command_similarity_groups
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE, select_commands
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.input_provenance import current_materialization
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.rules_capture_facts import AnalysisRow, NativeAnalysis, project_row
from codebench_pipeline.rules_contracts import Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow, CorpusSource
from codebench_pipeline.rules_similarity import capture_batches
from codebench_pipeline.runtime_instance import dataset_instance


class CommandSelectionTests(TestCase):
    def test_only_selected_originals_reach_labeling(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        cheat = RepositoryFixture(repository_config_fixture().dataset[0])
        sheet = (
            "---\r\n"
            "title: Caf\u00e9 metadata\r\n"
            "---\r\n"
            "cat [OPTION] [FILE]\r\n"
            "cat displays the contents of files.\r\n"
            "Outputs the file without changing it.\r\n"
            "Flags:\r\n"
            "-n     number lines\r\n"
            "---\r\n"
            "# Show the original text.\r\n"
            "cat 'alpha name.txt'\r\n"
            "cat 'beta name.txt'\r\n"
            "cat -n 'work notes.txt'\r\n"
            "cat -b 'other notes.txt'\r\n"
            "cat --number 'another name.txt'\r\n"
            "$ printf 'incomplete\r\n"
            "$ printf '%s' >\r\n"
        )
        cheat.file("cat", sheet.encode())
        kube, compose, tldr = fixture.repositories
        tldr.file("pages/common/cat.md", b"# cat\n\n- Display an example:\n\n`cat 'docs file.txt'`\n")
        fixture.repositories = (kube, compose, tldr, cheat)
        collection = fixture.spec.declared_collection
        assert collection is not None
        collection = collection.model_copy(update={
            "existing_datasets": SourceDeclaration.from_declaration(
                repository_branch_fixture("dataset", (kube, compose, cheat))
            ),
            "documentation_crawl": SourceDeclaration.from_declaration(
                repository_branch_fixture("documentation", (tldr,))
            ),
            "merge": collection.merge_config.model_copy(update={
                "repository_origin_weights": {
                    **collection.merge_config.repository_origin_weights,
                    cheat.origin.origin_id: 0.4,
                },
            }),
        })
        spec = fixture.spec.model_copy(update={"declared_collection": collection})
        registry = DatasetRegistry(home)
        registry.register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        requests: dict[str, dict[str, JsonValue]] = {}
        values = TypeAdapter(dict[str, JsonValue])

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            (row,), results = request_parts(body)
            if not results:
                candidate = values.validate_python(row["candidate"])
                requests[str(candidate["candidate_id"])] = candidate
            return fixture.infer(url, body, key, timeout)

        fixture.inference.side_effect = capture
        cycle = NativeDatasetCycle(home)
        stages = cycle.drain(instance, through_labeling=True, partition=spec.dataset_id)
        assert "labeling_attempts" in stages and "proposed_annotations" not in stages
        data = DatasetDataService(home, instance)

        def view(stage: str) -> object:
            return data.read_current(spec.dataset_id, stage).value

        filtered = FilteredCommandsTable.validate(view("filtered_commands"))
        selected = FilteredCommandsTable.validate(view("deduplicated_commands"))
        attempts = LabelingAttemptsTable.validate(view("labeling_attempts"))
        assert set(attempts["candidate_id"]) == set(selected["candidate_id"]) == set(requests)
        assert "Outputs the file without changing it." not in set(filtered["command"])
        assert "cat displays the contents of files." not in set(filtered["command"])
        assert "-n     number lines" not in set(filtered["command"])
        assert "printf '%s' >" in set(filtered["command"]) - set(selected["command"])
        cats = selected.loc[selected["util"] == "cat"]
        assert len(cats) == 3
        assert "cat 'docs file.txt'" in set(cats["command"])
        assert not cats["command"].str.contains("__codebench_file_").any()
        for candidate in cats.itertuples(index=False):
            request = requests[candidate.candidate_id]
            assert request["command"] == candidate.command
            assert request["context"] == candidate.context
            assert request["source_id"] == candidate.source_id
            assert request["source_url"] == candidate.source_url
            assert request["source_position"] == candidate.source_position
            if candidate.source_id.startswith("dataset:"):
                left, right = map(int, candidate.source_position.partition("characters ")[2].split(":"))
                assert sheet[left:right] == candidate.command
            assert "Café metadata" not in candidate.context

        evidence = values.validate_python(selected.attrs[COMMAND_SELECTION_EVIDENCE])
        groups = TypeAdapter(list[dict[str, list[str]]]).validate_python(evidence["groups"])
        cat_ids = set(filtered.loc[filtered["util"] == "cat", "candidate_id"])
        group = next(group for group in groups if set(group["member_ids"]) == cat_ids)
        assert len(cat_ids) == 6
        # All six pairwise distances among the four masked forms are 1/3.
        # The three distinct originals with the best rank win the ties.
        originals = filtered.loc[filtered["candidate_id"].isin(cat_ids)]
        ranked = originals.sort_values(["source_weight", "candidate_id"], ascending=[False, True])
        forms = ranked["command"].str.partition("'")[0]
        expected = tuple(ranked.loc[~forms.duplicated(), "candidate_id"][:3])
        assert tuple(group["selected_ids"]) == expected

        # Rules captures have no source weights. Equal weight should make
        # both entry points choose the same original IDs from these examples.
        equal_weight = FilteredCommandsTable.validate(originals.assign(source_weight=0.5))
        analyzer = BashGuardAnalyzer.from_environment()
        reranked = select_commands(
            equal_weight, DEFAULT_COMMAND_SIMILARITY, analyzer.command_analyses, analyzer.command_analysis_digest(),
        )
        gold = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="allow")
        rows = tuple(CorpusRow(id=row.candidate_id, command=row.command, gold=gold)
                     for row in equal_weight.itertuples(index=False))
        facts = []
        for row, document in zip(rows, analyzer.command_analyses(row.command for row in rows), strict=True):
            assert isinstance(document, NativeAnalysis)
            facts.append(project_row(row.id, row.command, gold, AnalysisRow(id=row.id, analysis=document)))
        comparisons = tuple(fact.comparison for fact in facts)
        assert all(comparison is not None for comparison in comparisons)
        (rules_group,) = command_similarity_groups(comparison for comparison in comparisons if comparison is not None)
        assert set(rules_group.member_ids) == cat_ids
        assert set(rules_group.selected_ids) == set(reranked["candidate_id"])
        corpus = Corpus(split="train", digest="a" * 64, rows=rows, sources=(
            CorpusSource(category="CAT-3", url="fixture", sha256="a" * 64),
        ))
        batches = capture_batches(corpus, tuple(facts), "CAT-3")
        assert {row.id for batch in batches for row in batch.rows} == set(rules_group.selected_ids)
        key = ("datasets", "deduplicated_commands")
        assert spec.dataset_id in data.artifacts.partitions(ArtifactKey(asset_key=key)).partitions
        page = data.artifacts.query(ArtifactQuery(asset_key=key, partition_key=spec.dataset_id))
        assert isinstance(page, ArtifactTable)
        assert page.page.total_rows == len(selected)
        assert {row.values["command"] for row in page.page.rows} == set(selected["command"])

        # A manual labeling-only run must stop before any provider call when
        # either selection or upstream merge policy has changed.
        job = cycle.definitions.get_implicit_global_asset_job_def()
        labeling = AssetKey(["datasets", "labeling_attempts"])
        selection = AssetKey(["datasets", "deduplicated_commands"])
        calls = fixture.inference.call_count
        changed_settings = DEFAULT_COMMAND_SIMILARITY.model_copy(update={"max_commands_per_similarity_group": 1})
        changed_merge = collection.merge_config.model_copy(update={"repository_origin_weights": {
            **collection.merge_config.repository_origin_weights, cheat.origin.origin_id: 0.95,
        }})
        for update, error in (
            ({"command_similarity": changed_settings}, "Materialize current deduplicated_commands"),
            ({"declared_collection": collection.model_copy(update={"merge": changed_merge})}, "Merge settings changed"),
        ):
            registry.register(spec.model_copy(update=update))
            refresh_registered_configuration(spec.dataset_id, home)
            failure = job.execute_in_process(
                instance=instance, partition_key=spec.dataset_id, asset_selection=[labeling], raise_on_error=False,
            )
            assert not failure.success
            assert any(error in str(event.step_failure_data.error) for event in failure.get_step_failure_events())
            assert fixture.inference.call_count == calls

        registry.register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        before = current_materialization(instance, selection, spec.dataset_id)
        assert before is not None
        with patch.object(BashGuardAnalyzer, "command_analysis_digest", return_value="b" * 64):
            failure = job.execute_in_process(
                instance=instance, partition_key=spec.dataset_id, asset_selection=[labeling], raise_on_error=False,
            )
            assert not failure.success
            assert any("command parser changed" in str(event.step_failure_data.error)
                       for event in failure.get_step_failure_events())
            assert fixture.inference.call_count == calls
            rerun = job.execute_in_process(
                instance=instance, partition_key=spec.dataset_id, asset_selection=[selection],
            )
            assert rerun.success
        after = current_materialization(instance, selection, spec.dataset_id)
        assert after is not None
        assert extract_data_version_from_entry(before.event_log_entry) != extract_data_version_from_entry(
            after.event_log_entry,
        )
