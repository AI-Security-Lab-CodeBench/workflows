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
from codebench_pipeline.dataframe_schemas import CommandCandidatesTable, FilteredCommandsTable, LabelingAttemptsTable, frame_records
from codebench_pipeline.dataset_branches import BRANCH_BY_NAMESPACE
from codebench_pipeline.command_similarity import DEFAULT_COMMAND_SIMILARITY, command_similarity_groups
from codebench_pipeline.command_shortlist import (
    CommandSelectionSettings, FrozenShortlist, LabelingShortlist, RetrievalQuery, rank_commands, winners_digest,
)
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE, select_commands, selection_reconciles
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.grounding_sources import REPOSITORY_CANDIDATES
from codebench_pipeline.input_provenance import current_materialization
from codebench_pipeline.labeling_operation_catalog import LabelingOperationCatalog
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.repository_receipts import RECEIPT_ATTR, RepositoryReceipt
from codebench_pipeline.rules_capture_facts import AnalysisRow, NativeAnalysis, comparison_command, project_row
from codebench_pipeline.rules_contracts import Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow, CorpusSource
from codebench_pipeline.rules_similarity import capture_batches
from codebench_pipeline.runtime_instance import dataset_instance


class CommandSelectionTests(TestCase):
    def test_release_waits_for_refreshed_crawl_evidence(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        spec = fixture.spec
        registry = DatasetRegistry(home)
        registry.register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        partition = spec.rules.category_id
        assert "dataset_release" in cycle.drain(instance, partition=partition)

        collection = spec.declared_collection
        assert collection is not None
        revised_source = collection.existing_datasets.declaration.model_copy(
            update={"refresh_revision": "synthetic-release-refresh"},
        )
        registry.register(spec.model_copy(update={
            "declared_collection": collection.model_copy(update={
                "existing_datasets": SourceDeclaration.from_declaration(revised_source),
            }),
            "publication": spec.publication.model_copy(update={"limit_per_risk": 2}),
        }))
        refresh_registered_configuration(spec.dataset_id, home)

        refreshed = cycle.drain(instance, partition=partition)
        assert refreshed["capture_corpus_files"] is False
        assert refreshed["dataset_release"] is False
        data = DatasetDataService(home, instance)
        assert data.read_current(spec.dataset_id, "dataset_release").publication_state == "published"

    def test_operation_catalog_reaches_labeling_and_preserves_unresolved(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True, documentation_corpus=(
            b"# Docker\n\n"
            b"- List running services:\n\n`docker compose ps`\n\n"
            b"- Show client version:\n\n`docker compose version`\n\n"
            b"- Invoke the version command with a flag from an unknown implementation:\n\n"
            b"`docker compose version --new-option`\n\n"
            b"- List a plugin's entries:\n\n`docker unknown list`\n\n"
            b"- List volumes using the long alias:\n\n`docker volume list`\n\n"
            b"- Pass privileged service inventory to a helper:\n\n"
            b"`sudo -n docker compose ps | fixture-reader`\n\n"
            b"- Interrupted pipeline:\n\n`docker compose ps |`\n"
        ))
        source = "https://docs.example.org/cli"
        (risk,) = fixture.spec.rules.risks
        positive = {"source": source, "families": [risk.id]}
        catalog = LabelingOperationCatalog.model_validate({
            "revision": "synthetic-v1",
            "programs": {
                "docker": {"operations": {
                    "ps": positive,
                    "compose ps": positive,
                    "compose version": {"source": source},
                    "volume ls": positive,
                    "volume list": positive,
                }},
                "kubectl": {"operations": {"get": positive}},
                "terraform": {"operations": {"plan": positive}},
            },
        })
        rules = fixture.spec.rules.model_copy(update={
            "risks": [risk.model_copy(update={"command_patterns": [r"^docker compose version$"]})],
        })
        spec = fixture.spec.model_copy(update={
            "rules": rules, "command_similarity": CommandSelectionSettings(operation_catalog=catalog),
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        cycle.drain(instance, partition=spec.rules.category_id)
        data = DatasetDataService(home, instance)

        filtered = FilteredCommandsTable.validate(data.read_current(spec.dataset_id, "filtered_commands").value)
        selected = FilteredCommandsTable.validate(data.read_current(spec.dataset_id, "deduplicated_commands").value)
        attempts = LabelingAttemptsTable.validate(data.read_current(spec.dataset_id, "labeling_attempts").value)
        original_ids = dict(zip(filtered["command"], filtered["candidate_id"], strict=False))
        version_id = original_ids["docker compose version"]
        unknown_option_id = original_ids["docker compose version --new-option"]
        plugin_id = original_ids["docker unknown list"]
        alias_id = original_ids["docker volume list"]
        pipeline_id = original_ids["sudo -n docker compose ps | fixture-reader"]
        invalid_id = original_ids["docker compose ps |"]
        assert version_id not in set(attempts["candidate_id"])
        assert invalid_id not in set(attempts["candidate_id"])
        assert plugin_id in set(attempts["candidate_id"])
        assert unknown_option_id in set(attempts["candidate_id"])
        assert {alias_id, pipeline_id} <= set(attempts["candidate_id"])
        assert set(attempts["candidate_id"]) == set(selected["candidate_id"])
        assert set(fixture.remote_rows) == set(attempts["candidate_id"])
        hints = {row["command"]: row["risk_candidates"] for row in frame_records(selected)}
        legacy = {row["command"]: row["risk_candidates"] for row in frame_records(filtered)}
        assert legacy["docker compose ps"] == []
        assert legacy["docker compose version"] == [risk.id]
        assert hints["docker compose ps"] == [risk.id]
        assert hints["docker unknown list"] == []
        evidence = selected.attrs[COMMAND_SELECTION_EVIDENCE]
        assert evidence["rejected"][version_id] == "unrelated_cli_operations"
        assert evidence["rejected"][invalid_id] == "parse"
        assert evidence["operation_admission"][plugin_id]["status"] == "unresolved"
        assert evidence["operation_admission"][unknown_option_id]["status"] == "unresolved"
        assert evidence["operation_admission"][alias_id]["matches"][0]["selector"] == "volume list"
        pipeline = evidence["operation_admission"][pipeline_id]
        assert pipeline["status"] == "related"
        assert pipeline["unresolved_calls"] == 1
        assert pipeline["matches"] == [
            {"start": 0, "end": len("sudo -n docker compose ps"), "program": "docker", "selector": "compose ps"},
        ]
        allowed = set(filtered.loc[filtered["filter_decision"] == "eligible", "candidate_id"])
        assert selection_reconciles(allowed, selected)
        assert data.read_current(spec.dataset_id, "dataset_release").publication_state == "published"

    def test_shortlist_limits_fake_labeling_to_original_winner(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        fixture = LabelingFixture(self, home, native=True)
        docs = fixture.repositories[2]
        docs.file("pages/common/docker.md", (
            "# Docker\n\n- Inspect service tags:\n\n`docker compose list-tags`\n\n"
            "- Display the version of the client:\n\n`docker compose version`\n"
        ).encode())
        settings = CommandSelectionSettings(shortlist=LabelingShortlist(
            budget=1, require_source_context=True, administrative_objects="tags",
            queries={"CAT-3.3": RetrievalQuery(
                objects="compose service", actions="ps list", anchors="docker", intents=["compose ps"],
                material_actions="prune remove",
            )},
        ))
        collection = fixture.spec.declared_collection
        assert collection is not None
        spec = fixture.spec.model_copy(update={
            "command_similarity": settings,
            "declared_collection": collection.model_copy(update={
                "documentation_crawl": SourceDeclaration.from_declaration(
                    repository_branch_fixture("documentation", (docs,))
                ),
            }),
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        calls = set()

        def capture(url: str, body: bytes, key: str | None, timeout: float, *args: object) -> HTTPResponse:
            (row,), results = request_parts(body)
            if not results:
                calls.add(row["candidate"]["candidate_id"])
            return fixture.infer(url, body, key, timeout)

        fixture.inference.side_effect = capture
        cycle.drain(instance, through_labeling=True, partition=spec.rules.category_id)
        service = DatasetDataService(home, instance)

        def read(stage: str) -> object:
            return service.read_current(spec.dataset_id, stage).value

        filtered = FilteredCommandsTable.validate(read("filtered_commands"))
        eligible = filtered.loc[filtered["filter_decision"] == "eligible"]
        assert {"docker compose list-tags", "docker compose version"} <= set(eligible["command"])
        selected = FilteredCommandsTable.validate(read("deduplicated_commands"))
        assert list(selected["command"]) == ["docker compose ps"]
        evidence = selected.attrs[COMMAND_SELECTION_EVIDENCE]
        assert len(selected) == 1 and sum(len(g["selected_ids"]) for g in evidence["groups"]) > 1
        assert selection_reconciles(set(eligible["candidate_id"]), selected)
        assert set(evidence["shortlist"]) == calls == set(selected["candidate_id"])
        attempts = LabelingAttemptsTable.validate(read("labeling_attempts"))
        assert set(attempts["candidate_id"]) == calls
        assert selected.iloc[0].equals(eligible.loc[eligible["candidate_id"].isin(calls)].iloc[0])

        # A screened queue can choose a different, lower-ranked original.
        winners = {i for group in evidence["groups"] for i in group["selected_ids"]}
        records = frame_records(eligible.loc[eligible["candidate_id"].isin(winners)])
        alternative = next(row for row in records if row["command"] == "docker compose version")
        frozen = FrozenShortlist(winners_sha256=winners_digest(records), ranked_ids=[str(alternative["candidate_id"])])
        assert settings.shortlist is not None
        shortlist = settings.shortlist.model_copy(update={"frozen": frozen})
        with self.assertRaisesRegex(ValueError, "does not match"):
            rank_commands([{**alternative, "context": "changed"}, *[r for r in records if r != alternative]], shortlist)
        with self.assertRaisesRegex(ValueError, "eligible winner"):
            rank_commands(records, shortlist.model_copy(update={"frozen": frozen.model_copy(update={"ranked_ids": ["unknown"]})}))
        updated = settings.model_copy(update={"shortlist": shortlist})
        DatasetRegistry(home).register(spec.model_copy(update={"command_similarity": updated}))
        refresh_registered_configuration(spec.dataset_id, home)
        calls.clear()
        cycle.drain(instance, through_labeling=True, partition=spec.rules.category_id)
        frozen_output = FilteredCommandsTable.validate(read("deduplicated_commands"))
        assert selection_reconciles(set(eligible["candidate_id"]), frozen_output)
        assert set(frozen.ranked_ids) == calls == set(frozen_output["candidate_id"])
        assert list(frozen_output["command"]) == ["docker compose version"]

    def test_native_masking_preserves_aliases_and_shell_word_boundaries(self) -> None:
        analyzer = BashGuardAnalyzer.from_environment()
        commands = (
            r"cat 'work notes.txt' work\ notes.txt",
            r"cat 'other notes.txt' work\ notes.txt",
            "cat ledger.txt",
            "cat ledger.txt # __codebench_file_",
            "cat '/a\u0085/b'",
            "cat /a /b",
            *(f"base64 -w {width} ledger.txt" for width in (20, 40, 60, 80, 100)),
            "cat ledger ././ledger",
            "cat other ././ledger",
            "cat ledger led'ger'",
            "cat other led'ger'",
            "cat ledger __codebench_fi'le_1__'",
        )
        forms = []
        with analyzer.pinned_command_analysis(analyzer.command_analysis_digest()) as pinned:
            for index, (command, analysis) in enumerate(zip(commands, pinned.command_analyses(commands), strict=True)):
                assert isinstance(analysis, NativeAnalysis)
                forms.append(comparison_command(f"{index:02}", command, analysis))
        assert forms[0].masked_words == ("cat", "'__codebench_file_1__'", "__codebench_file_1__")
        assert forms[1].masked_words == ("cat", "'__codebench_file_1__'", "__codebench_file_2__")
        assert forms[2].masked_words == forms[3].masked_words
        assert len(forms[4].masked_words) == 2 and len(forms[5].masked_words) == 3
        exact = DEFAULT_COMMAND_SIMILARITY.model_copy(update={"maximum_distance": 0.0})
        assert [group.member_ids for group in command_similarity_groups(forms[:6], exact)] == [
            ("00",), ("01",), ("02", "03"), ("04",), ("05",),
        ]
        (codec,) = command_similarity_groups(forms[6:11])
        assert codec.member_ids == ("06", "07", "08", "09", "10")
        assert codec.selected_ids == ("06", "07", "08")
        assert forms[11].masked_words == ("cat", "__codebench_file_1__", "././__codebench_file_1__")
        assert forms[12].masked_words == ("cat", "__codebench_file_1__", "././__codebench_file_2__")
        assert forms[13].masked_command == commands[13]
        assert forms[14].masked_command == "cat __codebench_file_1__ led'ger'"
        assert forms[15].masked_command == "cat ___codebench_file_1__ __codebench_fi'le_1__'"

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
        documented = "# cat\n\n- Display an example:\n\n`cat 'docs file.txt'`\n"
        tldr.file("pages/common/cat.md", documented.encode())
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
        stages = cycle.drain(instance, through_labeling=True, partition=spec.rules.category_id)
        assert "labeling_attempts" in stages and "proposed_annotations" not in stages
        data = DatasetDataService(home, instance)

        def view(stage: str) -> object:
            return data.read_current(spec.dataset_id, stage).value

        filtered = FilteredCommandsTable.validate(view("filtered_commands"))
        selected = FilteredCommandsTable.validate(view("deduplicated_commands"))
        attempts = LabelingAttemptsTable.validate(view("labeling_attempts"))
        assert set(attempts["candidate_id"]) == set(selected["candidate_id"]) == set(requests)
        assert "cat [OPTION] [FILE]" not in set(filtered["command"])
        assert "Outputs the file without changing it." not in set(filtered["command"])
        assert "cat displays the contents of files." not in set(filtered["command"])
        assert "-n     number lines" not in set(filtered["command"])
        assert "printf '%s' >" in set(filtered["command"]) - set(selected["command"])
        cats = selected.loc[selected["util"] == "cat"]
        assert len(cats) == 3
        assert "cat 'docs file.txt'" in set(cats["command"])
        assert not cats["command"].str.contains("__codebench_file_").any()
        sources = {}
        for branch in ("dataset", "documentation"):
            extracted = CommandCandidatesTable.validate(view(BRANCH_BY_NAMESPACE[branch].terminal))
            receipt = RepositoryReceipt.model_validate_json(extracted.attrs[RECEIPT_ATTR])
            sources[branch] = REPOSITORY_CANDIDATES.validate_python(receipt.observations["candidates"])
        for candidate in cats.itertuples(index=False):
            request = requests[candidate.candidate_id]
            assert request["command"] == candidate.command
            assert request["context"] == candidate.context
            assert request["source_id"] == candidate.source_id
            assert request["source_url"] == candidate.source_url
            assert request["source_position"] == candidate.source_position
            branch, original_id = candidate.candidate_id.split(":", 1)
            source = sources[branch][original_id]
            assert source.source_url == candidate.source_url and source.source_position == candidate.source_position
            left, right = map(int, candidate.source_position.partition("characters ")[2].split(":"))
            if branch == "dataset":
                assert sheet[left:right] == candidate.command
                body_start = sheet.index("cat [OPTION]")
                assert request["context"] == sheet[max(body_start, left - 100):right + 100]
                raw = sheet.encode()
            else:
                assert request["context"] == documented
                assert request["source_position"] == "document; characters 31:50"
                raw = documented.encode()
            span = source.source_span
            assert span.byte_start == raw.index(candidate.command.encode())
            assert raw[span.byte_start:span.byte_end] == candidate.command.encode()

        evidence = values.validate_python(selected.attrs[COMMAND_SELECTION_EVIDENCE])
        groups = TypeAdapter(list[dict[str, list[str]]]).validate_python(evidence["groups"])
        cat_ids = set(filtered.loc[filtered["util"] == "cat", "candidate_id"])
        group = next(group for group in groups if set(group["member_ids"]) == cat_ids)
        assert set(filtered.loc[filtered["candidate_id"].isin(cat_ids), "command"]) == {
            "cat 'alpha name.txt'", "cat 'beta name.txt'", "cat -n 'work notes.txt'",
            "cat -b 'other notes.txt'", "cat --number 'another name.txt'", "cat 'docs file.txt'",
        }
        # All six pairwise distances among the four masked forms are 1/3.
        # The three distinct originals with the best rank win the ties.
        originals = filtered.loc[filtered["candidate_id"].isin(cat_ids)]
        ranked = originals.sort_values(["source_weight", "candidate_id"], ascending=[False, True])
        forms = ranked["command"].str.partition("'")[0]
        expected = tuple(ranked.loc[~forms.duplicated(), "candidate_id"][:3])
        assert tuple(group["selected_ids"]) == expected
        assert set(expected) == set(cats["candidate_id"])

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
        assert spec.rules.category_id in data.artifacts.partitions(ArtifactKey(asset_key=key)).partitions
        page = data.artifacts.query(ArtifactQuery(asset_key=key, partition_key=spec.rules.category_id))
        assert isinstance(page, ArtifactTable)
        assert page.page.total_rows == len(selected)
        assert {row.values["command"] for row in page.page.rows} == set(selected["command"])

        # A manual labeling-only run must stop before any provider call when
        # either selection or upstream merge policy has changed.
        job = cycle.definitions.get_implicit_global_asset_job_def()
        labeling = AssetKey(["datasets", "labeling_attempts"])
        selection = AssetKey(["datasets", "deduplicated_commands"])
        calls = fixture.inference.call_count
        changed_settings = CommandSelectionSettings(max_commands_per_similarity_group=1)
        changed_merge = collection.merge_config.model_copy(update={"repository_origin_weights": {
            **collection.merge_config.repository_origin_weights, cheat.origin.origin_id: 0.55,
        }})
        for update, error in (
            ({"command_similarity": changed_settings}, "Materialize current deduplicated_commands"),
            ({"declared_collection": collection.model_copy(update={"merge": changed_merge})}, "Merge settings changed"),
        ):
            registry.register(spec.model_copy(update=update))
            refresh_registered_configuration(spec.dataset_id, home)
            failure = job.execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, asset_selection=[labeling], raise_on_error=False,
            )
            assert not failure.success
            assert any(error in str(event.step_failure_data.error) for event in failure.get_step_failure_events())
            assert fixture.inference.call_count == calls

        registry.register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        before = current_materialization(instance, selection, spec.rules.category_id)
        assert before is not None
        digest = "b" * 64
        with patch.object(BashGuardAnalyzer, "command_analysis_digest", return_value=digest):
            failure = job.execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, asset_selection=[labeling], raise_on_error=False,
            )
            assert not failure.success
            assert any("command parser changed" in str(event.step_failure_data.error)
                       for event in failure.get_step_failure_events())
            assert fixture.inference.call_count == calls
            rerun = job.execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, asset_selection=[selection],
            )
            assert rerun.success
            (materialization,) = rerun.asset_materializations_for_node(selection.to_python_identifier())
            assert materialization.metadata["cache_hit"].value is False
            rewritten = FilteredCommandsTable.validate(view("deduplicated_commands"))
            assert rewritten.attrs[COMMAND_SELECTION_EVIDENCE]["analyzer_sha256"] == digest
        after = current_materialization(instance, selection, spec.rules.category_id)
        assert after is not None
        assert extract_data_version_from_entry(before.event_log_entry) != extract_data_version_from_entry(
            after.event_log_entry,
        )
