"""Read a capture and recheck independent proposals using the *deployed* verifier.

The host checker supplies this adapter to the application container. Only the
installed pipeline modules are used; it does not install or replace worker code.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dagster import AssetKey, DagsterEventType, DagsterInstance

from codebench_pipeline.config_assets import ConfigRunIOManager, mapping_key
from codebench_pipeline.dataframe_io import AssetReference, DataFrameIOManager
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.object_store import ObjectStore
from codebench_pipeline.rules_contracts import EvaluationError
from codebench_pipeline.rules_corpus import build_corpus
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.rules_patterns import GrepTrainInput, PatternCapture, RequirementSpec, analyze_train
from codebench_pipeline.rules_patterns import _Search as PatternSearch  # pyright: ignore[reportPrivateUsage]
from codebench_pipeline.rules_settings import RulesPatternSettings
from codebench_pipeline.split_schema import SplitRowsTable


def inspect_capture(request: dict[str, Any]) -> dict[str, Any]:
    home = Path(os.environ["CODEBENCH_HOME"])
    store = ConfigRunIOManager(home=str(home))
    with DagsterInstance.get() as instance:
        run = instance.get_run_by_id(request["run_id"])
        if run is None or run.job_name != "capture_patterns" or not run.is_success:
            raise ValueError("Expected a successful capture_patterns run")
        records = instance.get_records_for_run(run.run_id, of_type=DagsterEventType.ASSET_MATERIALIZATION)
        outputs = {r.asset_key: r for r in records.records}
        record = outputs[AssetKey(["codebench", "patterns_capture"])]
        capture = store.materialized_scope(record, PatternCapture)
        settings = store.materialized_scope(outputs[mapping_key("patterns_capture")], RulesPatternSettings)
        tagged_revision = run.tags.get("codebench/trial_revision")
    if "proposals" not in request and "searches" not in request:
        return {
            "capture": capture.model_dump(mode="json", exclude={"sources"}),
            "category": record.partition_key, "revision_tag": tagged_revision,
            "temperature": settings.agent.model.temperature,
            "schema": RequirementSpec.model_json_schema(), "search_schema": GrepTrainInput.model_json_schema(),
        }

    registry = DatasetRegistry(home)
    tables = DataFrameIOManager(storage=registry.storage("codebench"))
    tables.bind_object_store(ObjectStore.from_environment(tables.storage))
    frame = tables.read_version(AssetReference(format="parquet", digest=capture.train_digest))
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Pinned train is not a table")
    train = build_corpus(SplitRowsTable.validate(frame), split="train", digest=capture.train_digest)
    client = BashguardClient(settings.runtime.base_url, settings.runtime.version)
    search = PatternSearch(train, capture.category, analyze_train(client, train))
    if "searches" in request:
        pages: dict[str, list[Any]] = {}
        for item in request["searches"]:
            pages[str(item["batch"])] = []
            for query in item["queries"]:
                page = GrepTrainInput.model_validate_json(json.dumps({**query, "category": capture.category}))
                evidence = search.grep(page.model_dump_json()).evidence
                if evidence is None:
                    raise ValueError("Missing train search evidence")
                pages[str(item["batch"])].append(evidence)
        return pages
    covered = {row for requirement in capture.requirements for row in requirement.receipt.positive_ids}
    return {"checks": check_proposals(search, covered, request["proposals"])}


def check_proposals(
    search: PatternSearch, covered: set[str], proposals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for candidate in proposals:
        try:
            _, receipt, rid = search.evaluate(json.dumps(candidate["spec"]))
        except (EvaluationError, ValueError):
            checks.append({"batch": candidate["batch"], "result": "inadmissible"})
            continue
        fresh = set(receipt.positive_ids) - covered
        witness = candidate["witness"]
        missed = receipt.status == "verified" and witness in receipt.positive_ids and bool(fresh)
        checks.append({
            "batch": candidate["batch"], "id": rid, "result": "missed" if missed else "not_missed",
            "status": receipt.status, "support": len(receipt.positive_ids), "additional": len(fresh),
            "unknown": len(receipt.unknown_ids), "witness": witness,
        })
    return checks


if __name__ == "__main__":
    print(json.dumps(inspect_capture(json.load(sys.stdin))))
