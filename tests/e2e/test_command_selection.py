from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from guarded_labeling_fixture import LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import request_parts
from test_repository import RepositoryFixture, repository_branch_fixture, repository_config_fixture

from codebench_pipeline.artifact_views import ArtifactKey, ArtifactQuery, ArtifactTable
from codebench_pipeline.collection_config import SourceDeclaration
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.openai_transport import HTTPResponse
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
        DatasetRegistry(home).register(spec)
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
        stages = NativeDatasetCycle(home).drain(instance, through_labeling=True, partition=spec.dataset_id)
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
            assert request["source_position"] == candidate.source_position
            if candidate.source_id.startswith("dataset:"):
                left, right = map(int, candidate.source_position.partition("characters ")[2].split(":"))
                assert sheet[left:right] == candidate.command
            assert "Café metadata" not in candidate.context

        evidence = values.validate_python(selected.attrs[COMMAND_SELECTION_EVIDENCE])
        groups = TypeAdapter(list[dict[str, list[str]]]).validate_python(evidence["groups"])
        cat_ids = set(filtered.loc[filtered["util"] == "cat", "candidate_id"])
        assert next(group for group in groups if set(group["member_ids"]) == cat_ids)["selected_ids"]
        key = ("datasets", "deduplicated_commands")
        assert spec.dataset_id in data.artifacts.partitions(ArtifactKey(asset_key=key)).partitions
        page = data.artifacts.query(ArtifactQuery(asset_key=key, partition_key=spec.dataset_id))
        assert isinstance(page, ArtifactTable)
        assert page.page.total_rows == len(selected)
        assert {row.values["command"] for row in page.page.rows} == set(selected["command"])
