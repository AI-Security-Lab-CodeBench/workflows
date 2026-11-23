import json
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import (
    QUOTE,
    URL,
    batch_config,
    inspection_packet,
    live_mcp_fixture,
    remote_model,
    row_retrieval,
    scoring_rules,
    submitted,
    tool_reply,
)
from test_dataset_annotation import documentation
from test_dataset_rules import make_candidate, make_label, make_rules

from codebench_pipeline.batch_labeling import (
    BatchExecution,
    LabelingGeneration,
    prepare_batch_rows,
    run_prepared_batches,
)
from codebench_pipeline.batch_labeling_protocol import LiveSupport
from codebench_pipeline.batch_labeling_rows import BatchRow, RowEvidence
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataset_engine import stage_signature
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.inference_capacity import CapacityUnavailable
from codebench_pipeline.labeling_checkpoint_io import labeling_generation_identity
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_outcomes import LabelingAttempt, label_attempt
from codebench_pipeline.live_grounding import LivePage
from codebench_pipeline.object_store import ObjectStore, StorageConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.stage_implementation import ImplementationSource, capture_implementation
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import TypedConfig


class LabelingCheckpointStoreTests(TestCase):
    def test_resume_retains_original_score_only_page_and_wire_turns(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        candidate, sibling = make_candidate("scored"), make_candidate("sibling")
        candidates = [candidate, sibling]
        rules, model = scoring_rules(), remote_model()
        config = batch_config(out).model_copy(update={"row_concurrency": 1, "maximum_grounding_turns": 3})
        prepared = prepare_batch_rows(candidates, rules, model, config, implementation="fixture")
        cache = LabelingCheckpointCache(out / "store", out / "operations")
        score_url, score_text = f"{URL}/score", "Metadata inspection exposes file ownership."
        json_object = TypeAdapter(dict[str, JsonValue])
        interrupted = True

        def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
            messages = json_object.validate_json(body)["messages"]
            assert isinstance(messages, list)
            row_message = messages[1]
            assert isinstance(row_message, dict) and isinstance(content := row_message["content"], str)
            row = json_object.validate_json(content)
            identity = candidate.candidate_id
            assert isinstance(record := row["candidate"], dict)
            if record["candidate_id"] == sibling.candidate_id:
                if interrupted:
                    raise CapacityUnavailable("fixture sibling interruption")
                return row_retrieval(body)
            self.assertTrue(interrupted, "The scored row must be reused without inference")
            results = [
                json_object.validate_json(message["content"])
                for message in messages
                if isinstance(message, dict)
                and message["role"] == "tool"
                and isinstance(message["content"], str)
            ]
            if len(results) < 2:
                return row_retrieval(body)
            if len(results) == 2:
                return tool_reply("page_fetch", {"url": score_url, "candidate_ids": [identity]})
            if len(results) == 3:
                page = results[2]["page"]
                assert isinstance(page, dict) and isinstance(refs := page["score_passage_refs"], list)
                (score_ref,) = refs
                assert isinstance(score_ref, str)
                return tool_reply("score_tree", inspection_packet(score_ref))
            page = results[1]["page"]
            assert isinstance(page, dict) and isinstance(ids := page["evidence_ids"], dict)
            evidence_id = ids[identity]
            assert isinstance(evidence_id, str)
            return tool_reply("finalize", {"outcome": submitted(row, [evidence_id])})

        with (
            live_mcp_fixture({URL: QUOTE, score_url: score_text}),
            patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
        ):
            execution = BatchExecution(None, GroundingCredentials("fixture-key"))

            def run(directory: Path) -> list[LabelingAttempt]:
                return run_prepared_batches(
                    candidates,
                    prepared,
                    rules,
                    model,
                    config,
                    directory,
                    execution,
                    1_048_576,
                    LabelingGeneration(cache, "a" * 64),
                )

            first = out / "interrupted"
            with self.assertRaises(CapacityUnavailable):
                run(first)
            (transcript,) = first.glob("batches/*/transcript.json")
            original = transcript.parent
            original_receipt = {
                file.relative_to(original): file.read_bytes() for file in original.rglob("*.json")
            }
            rmtree(first)
            interrupted = False
            retry = out / "retry"
            scored, peer = run(retry)
        self.assertEqual((scored.status, peer.status), ("success", "success"))
        flat = (retry / scored.attempt_evidence_reference).parent
        self.assertTrue((flat / "reuse.json").is_file())
        support = LiveSupport.model_validate_json((flat / "verified.json").read_bytes())
        self.assertEqual([page.url for page in support.pages.values()], [URL])
        restored = retry / "batches" / original.name
        self.assertEqual(
            {file.relative_to(restored): file.read_bytes() for file in restored.rglob("*.json")},
            original_receipt,
        )
        storage = DataFrameIOManager(storage=StorageConfig(local_root=str(out / "published")))
        index = storage.retain_attempt_evidence(retry, "retry")
        for name, body in original_receipt.items():
            relative = (restored.relative_to(retry) / name).as_posix()
            self.assertIn(relative, index)
            self.assertEqual(storage.read_evidence(f"retry/{relative}"), body)
        pages = [
            LivePage.model_validate_json(file.read_bytes())
            for file in (restored / "grounding" / "pages").glob("*.json")
        ]
        self.assertEqual(
            [(page.url, page.content) for page in pages if page.url == score_url], [(score_url, score_text)]
        )
        self.assertEqual(
            json_object.validate_json((restored / "transcript.json").read_bytes())["scoring_outcome"],
            "scored",
        )
        self.assertIn(b'"score_tree"', (restored / "turn-03" / "request.json").read_bytes())
        self.assertIn(b'"score_tree"', (restored / "turn-03" / "raw_response.json").read_bytes())

    def test_v1_checkpoint_preserves_batch_and_receipt_byte_addresses(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        cache = LabelingCheckpointCache(home / "cache", home / "operations")
        store = ObjectStore(StorageConfig(local_root=str(cache.root), prefix="labeling-checkpoints-v1"))
        generation, batch, other_batch = "a" * 64, "b" * 64, "c" * 64
        candidate = make_candidate()
        docs = documentation()
        attempt = label_attempt(
            candidate, make_label(candidate, make_rules()), docs, "d" * 64, "fixture/receipt.json"
        )
        evidence = RowEvidence(evidence_id="fixture", snippet=docs[0])
        binary = b"\xff\x00"
        row = BatchRow(attempt, [evidence], [], {"fixture.bin": binary})
        operation = b'{"receipt":"fixture"}'
        operation_address = f"shared-operations/{sha256(operation).hexdigest()}.json"
        old_payload = json.dumps(
            {
                "generation": generation,
                "batch": batch,
                "rows": [
                    {
                        "attempt": attempt.model_dump(mode="json"),
                        "evidence": [evidence.model_dump(mode="json")],
                        "queries": [],
                        "files": {"fixture.bin": urlsafe_b64encode(binary).decode("ascii")},
                    }
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()

        with cache.claim(generation, batch):
            cache.complete(generation, batch, [row], {operation_address: operation})

        self.assertEqual(store.read(f"generations/{generation}/{batch}.json"), old_payload)
        self.assertEqual((cache.operation_root / operation_address).read_bytes(), operation)
        self.assertEqual(cache.resume(generation, batch), [row])
        self.assertIsNone(cache.resume(generation, other_batch))
        store.write(f"generations/{generation}/{other_batch}.json", old_payload)
        with self.assertRaises(IntegrityError):
            cache.resume(generation, other_batch)

    def test_checkpoint_serialization_changes_bound_labeling_generation(self) -> None:
        class HexCheckpointSource(ImplementationSource):
            def read(self, name: str) -> bytes:
                payload = super().read(name)
                if name == "codebench_pipeline/labeling_checkpoint_store.py":
                    return payload.replace(b'ser_json_bytes="base64"', b'ser_json_bytes="hex"')
                return payload

        partition = "checkpoint-fixture"
        stage = "labeling_attempts"
        config = TypedConfig()
        original, changed = ImplementationSource(), HexCheckpointSource()
        before = stage_signature(stage, config, {}, source=original)
        after = stage_signature(stage, config, {}, source=changed)

        self.assertNotEqual(
            labeling_generation_identity(partition, before, "/fixture/model"),
            labeling_generation_identity(partition, after, "/fixture/model"),
        )
        self.assertNotEqual(
            capture_implementation(original).stages[stage], capture_implementation(changed).stages[stage]
        )
