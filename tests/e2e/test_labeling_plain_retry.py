import json
from pathlib import Path
from unittest.mock import patch

import pytest
from test_batch_labeling import QUOTE, URL, batch_config, live_mcp_fixture, remote_model, row_retrieval
from test_dataset_rules import make_candidate, make_rules

from codebench_pipeline.batch_labeling import (
    BatchExecution,
    LabelingGeneration,
    prepare_batch_rows,
    run_prepared_batches,
)
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.inference_capacity import CapacityUnavailable
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.openai_transport import HTTPResponse


def test_plain_retry_restores_original_wire_receipts(tmp_path: Path) -> None:
    rows = [make_candidate("first"), make_candidate("second")]
    rules, model = make_rules(), remote_model()
    config = batch_config(tmp_path).model_copy(update={"inference_mode": "plain", "capacity": None, "row_concurrency": 1})
    assert rules.scoring_tree is None and config.jury is None
    prepared = prepare_batch_rows(rows, rules, model, config, implementation="fixture")
    generation = LabelingGeneration(LabelingCheckpointCache(tmp_path / "cache", tmp_path / "operations"), "a" * 64)
    retry = False

    def infer(_url: str, body: bytes, _key: str | None, _timeout: float) -> HTTPResponse:
        identity = json.loads(json.loads(body)["messages"][1]["content"])["candidate"]["candidate_id"]
        if not retry and identity == "second":
            raise CapacityUnavailable("fixture interruption")
        assert not retry or identity == "second"
        return row_retrieval(body)

    def run(out: Path):
        return run_prepared_batches(rows, prepared, rules, model, config, out,
                                    BatchExecution(None, GroundingCredentials("fixture-key")), 1_048_576, generation)

    with live_mcp_fixture({URL: QUOTE}), patch("codebench_pipeline.batch_labeling.plain_complete", side_effect=infer):
        with pytest.raises(CapacityUnavailable):
            run(tmp_path / "failed")
        retry = True
        first, second = run(tmp_path / "resumed")
    assert first.status == second.status == "success"
    receipt = tmp_path / "resumed" / first.attempt_evidence_reference
    assert receipt.with_name("reuse.json").is_file()
    conversation = Path("batches") / json.loads(receipt.read_bytes())["conversation_id"]

    def files(run_dir: str) -> dict[Path, bytes]:
        directory = tmp_path / run_dir / conversation
        return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*.json")}

    original = files("failed")
    assert {Path("turn-00/request.json"), Path("turn-00/raw_response.json"), Path("transcript.json")} <= original.keys()
    assert any(p.parts[:2] == ("grounding", "pages") for p in original)
    assert files("resumed") == original
