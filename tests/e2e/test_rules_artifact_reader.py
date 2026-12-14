from pathlib import Path
from typing import NamedTuple

import pandas as pd
from dagster import AssetKey, AssetsDefinition, DagsterInstance, Definitions, asset, materialize
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from pydantic import BaseModel, JsonValue
from starlette.testclient import TestClient
from test_declared_dataset_graph import fixture_spec
from test_rules_pipeline import _split

from codebench_pipeline.artifact_views import (
    ArtifactDataService,
    ArtifactJSON,
    ArtifactPartitions,
    ArtifactTable,
)
from codebench_pipeline.config_assets import ConfigRunIOManager, mapping_key, mapping_type, rules_policy_path
from codebench_pipeline.data_api import make_dataset_api
from codebench_pipeline.dataset_artifacts import DatasetArtifactCatalog
from codebench_pipeline.dataset_cli import configure_rules
from codebench_pipeline.dataset_registry import DatasetRegistry, StoredObjectLocation
from codebench_pipeline.dataset_storage_io import dataset_storage_io
from codebench_pipeline.definitions import build_definitions
from codebench_pipeline.grounding_tools import LiveGroundingConfig
from codebench_pipeline.object_store import StorageConfig, sha256
from codebench_pipeline.rules_artifacts import FinalizedRules, RulesCaptureArtifact, RulesDedupArtifact
from codebench_pipeline.rules_construction import Construction, ConstructionDecision, ConstructionFinish
from codebench_pipeline.rules_contracts import Bundle, EvaluationReceipt, Fixture, Labels, NativeRule, Package
from codebench_pipeline.rules_grader import Grade, Review
from codebench_pipeline.rules_learning import CaptureResult
from codebench_pipeline.rules_patterns import PatternCapture, PatternQuery, Requirement, SearchReceipt
from codebench_pipeline.rules_registration_config import (
    GuidePin,
    HistoricalRegisteredRules,
    HistoricalRulesPolicy,
    RegisteredRules,
    RulesRuntime,
    SplitPin,
)
from codebench_pipeline.rules_sample_assets import sample_key, sample_scope
from codebench_pipeline.rules_settings import (
    CAPTURE_PARTITIONS,
    RULES_PARTITIONS,
    AgentSettings,
    LearningPins,
    LearningPolicy,
    RulesCaptureSettings,
    RulesConstructionSettings,
    RulesDedupSettings,
    RulesEvalSettings,
    RulesFinalizeSettings,
    RulesFullFinalizeSettings,
    RulesPatternSettings,
    RulesSampleSettings,
)
from codebench_pipeline.rules_similarity import AgentRun, CaptureDecision, CapturedRule, DedupResult
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.train_assets import register_dataset_partitions
from codebench_pipeline.train_config import MergeSettings
from codebench_pipeline.typed_config import ConfigArtifact

_ORIGIN = "http://127.0.0.1:3000"
_HEADERS = {"Origin": _ORIGIN}
_PRIVATE = "SYNTHETIC_PRIVATE"
_RULE = "cat-3.capture-0001-01"
_PREDICATE = "argv == ['synthetic-inspect']"
_BUNDLE_SHA = "d" * 64
_VALIDATOR: type[Validator] = Draft202012Validator


class _Example(NamedTuple):
    key: tuple[str, str]
    partition: str | None
    output: BaseModel


class _LegacyCaptureSettings(ConfigArtifact):
    pins: LearningPins
    category: str
    runtime: RulesRuntime
    agent: AgentSettings


class _LegacyEvalSettings(ConfigArtifact):
    pins: LearningPins
    runtime: RulesRuntime
    test: SplitPin


def _private_asset(item: _Example) -> AssetsDefinition:
    @asset(
        key=AssetKey(item.key),
        partitions_def=(None if item.partition is None else
                        RULES_PARTITIONS if item.partition == "codebench" else CAPTURE_PARTITIONS),
        io_manager_key="config_run_io_manager",
        dagster_type=mapping_type(type(item.output)),
    )
    def synthetic_private_output() -> BaseModel:
        return item.output

    return synthetic_private_output


def _examples(settings: HistoricalRulesPolicy) -> tuple[_Example, ...]:
    assert settings.train is not None and settings.test is not None
    pins = LearningPins(
        test=settings.test, categories=settings.categories, runtime_version=settings.runtime.version,
        guide_sha256=settings.prompt_guide.sha256,
    )
    policy = LearningPolicy.project(settings)
    sources = {category: sha256(category.encode()) for category in settings.categories}
    manifests = MergeSettings(category_digests=sources)
    agent = AgentSettings.model_validate({
        "model": {
            "provider": "openai_compatible", "model": _PRIVATE + "_MODEL",
            "base_url": "http://synthetic-private.invalid/v1", "api_key_env": _PRIVATE + "_KEY",
        },
        "backend_revision": _PRIVATE + "_BACKEND", "max_request_bytes": 1200, "guide": _PRIVATE + "_GUIDE",
    })
    runtime = settings.runtime
    labels = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="allow")
    rule = NativeRule(
        id=_RULE, scope="", when=_PREDICATE, labels=labels,
        rationale=_PRIVATE + "_RATIONALE", sources=("https://example.invalid/" + _PRIVATE,),
    )
    commented = rule.model_copy(update={
        "id": "cat-3.capture-0001-02", "when": f"{_PREDICATE} // {_PRIVATE}_COMMENT",
        "capture_guarded": True,
    })
    named = rule.model_copy(update={
        "id": "cat-3.capture-0001-03", "scope": "ast",
        "when": f"tree.Statements.exists({_PRIVATE}_identifier, {_PRIVATE}_identifier.Program == 'pwd')",
        "capture_guarded": True,
    })
    package = Package(rule=rule, tests=(Fixture(command=_PRIVATE + "_COMMAND", expected=labels),))
    receipt = EvaluationReceipt(
        runtime_version=runtime.version, bundle_sha256=_BUNDLE_SHA, split="test",
        corpus_digest=pins.test.digest, rows=(), hit_sets=(),
    )
    run = AgentRun(
        model=agent.model.model, backend_revision=agent.backend_revision, guide_sha256=pins.guide_sha256,
        request_sha256=("e" * 64,), status="finished", failures=(),
    )
    captured = CapturedRule(package=package.model_copy(update={"rule": commented}), singleton=receipt)
    variable = CapturedRule(package=package.model_copy(update={"rule": named}), singleton=receipt)
    captures = [
        _Example(("codebench", "rules_capture"), category, RulesCaptureArtifact(
            category=category, sources_digest=sources[category], guide_sha256=pins.guide_sha256,
            inference_digest=agent.inference_digest,
            result=CaptureResult(
                corpus_digest=pins.test.digest, runtime_version=runtime.version,
                batches=(CaptureDecision(
                    batch_id=f"{category.lower()}.capture-0001", row_ids=(_PRIVATE + "_ROW",),
                    justification=_PRIVATE + "_JUSTIFICATION", rules=(captured, variable) if category == "CAT-3" else (),
                    run=run,
                ),),
            ),
        ))
        for category in settings.categories
    ]
    patterns = PatternCapture(
        category="CAT-3", test_digest=pins.test.digest, test_rows=pins.test.row_count,
        seeds=pins.test, selection=policy.sample, parser_version=runtime.version, guide_sha256=pins.guide_sha256,
        inference_digest=agent.inference_digest, sources=(), runs=(run,),
        requirements=(Requirement(
            id="cat-3.req-" + "a" * 20, condition="WHEN a", query=PatternQuery(prefix=("pwd",)),
            decision=labels, witnesses=(), receipt=SearchReceipt(
                test_digest=pins.test.digest, rows_scanned=5, positive_ids=(f"test:{pins.test.digest}:0",),
                counterexample_ids=(), unknown_ids=(),
            ),
        ),),
    )
    grade = Grade(verdict="accept", rationale=_PRIVATE + "_GRADE", variants=(_PRIVATE + "_VARIANT",),
                  counterexamples=(_PRIVATE + "_COUNTER", _PRIVATE + "_OTHER"))
    bundle = Bundle(rules=(rule, commented, named))
    return (
        *captures,
        _Example(("codebench", "patterns_capture"), "CAT-3", patterns),
        _Example(("codebench", "rules_construction"), "CAT-3", Construction(
            capture=patterns, capture_digest=sha256(patterns.model_dump_json().encode()),
            runtime_version=runtime.version, guide_sha256=pins.guide_sha256, inference_digest=agent.inference_digest,
            decisions=(ConstructionDecision(
                requirement_id=patterns.requirements[0].id, candidates=(), run=run,
                finish=ConstructionFinish(status="runtime_gap", explanation=_PRIVATE + "_BLOCKER"),
            ),),
        )),
        _Example(("datasets", "map_patterns_capture_config"), "CAT-3", RulesPatternSettings(
            category="CAT-3", runtime=runtime, agent=agent,
            test_sample=RulesSampleSettings(selection=policy.sample, sources=manifests),
        )),
        _Example(("datasets", "map_rules_construction_config"), "CAT-3", RulesConstructionSettings(
            category="CAT-3", runtime=runtime, agent=agent, guide_sha256=pins.guide_sha256,
        )),
        *(
            _Example(tuple(key.path), None, RulesSampleSettings(selection=policy.sample, sources=manifests))
            for key in (
                sample_key("test"),
                mapping_key(sample_scope("test")),
            )
        ),
        _Example(("datasets", "map_rules_capture_config"), "CAT-3", RulesCaptureSettings(
            category="CAT-3", runtime=runtime, agent=agent, sources_digest=sources["CAT-3"],
            train_sample=RulesSampleSettings(selection=policy.sample, sources=manifests),
            guide_sha256=pins.guide_sha256,
            grounding=LiveGroundingConfig(allowed_domains=["example.invalid"]),
        )),
        _Example(("datasets", "map_rules_capture_config"), "CAT-4", _LegacyCaptureSettings(
            pins=pins, category="CAT-4", runtime=runtime, agent=agent,
        )),
        _Example(("datasets", "map_rules_dedup_config"), "codebench", RulesDedupSettings(
            policy=policy, runtime=runtime, agent=agent, test_sources=manifests,
        )),
        _Example(("datasets", "map_rules_finalize_config"), None, RulesFullFinalizeSettings(
            policy=policy, runtime=runtime, test_sources=manifests, grader=agent,
            non_deny_controls=settings.non_deny_controls, inference_digest=agent.inference_digest,
        )),
        _Example(("datasets", "map_rules_eval_config"), None, RulesEvalSettings(
            policy=policy, runtime=runtime, test_sources=manifests, grader_inference_digest=agent.inference_digest,
        )),
        _Example(("codebench", "rules_dedup"), None, RulesDedupArtifact(
            pins=pins, result=DedupResult(
                corpus_digest=pins.test.digest, runtime_version=runtime.version, nominations=(),
                decisions=(), remaining_nominations=(), packages=(package,),
            ),
        )),
        _Example(("codebench", "rules_finalize"), None, FinalizedRules(
            pins=pins, bundle=bundle, bundle_sha256=sha256(bundle.model_dump_json().encode()), replay_digest=_BUNDLE_SHA,
            packages=tuple(Package(rule=r, tests=grade.fixtures(r.labels)) for r in bundle.rules),
            reviews={r.id: Review(grade=grade, run=run) for r in bundle.rules}, rejected_inputs=(),
            test_sources_digest=_BUNDLE_SHA, pattern_guide_sha256=_BUNDLE_SHA, construction_prompt_sha256=_BUNDLE_SHA,
            grader_policy_sha256=_BUNDLE_SHA, grader_inference_digest=agent.inference_digest, finalization_policy_version=5,
        )),
    )


def _materialize_parquet(home: Path, instance: DagsterInstance) -> str:
    registration = home / "dataset-specifications" / "codebench"
    registration.mkdir(parents=True)
    payload = StoredObjectLocation(
        dataset_id="codebench", storage=StorageConfig(local_root=str(home / "objects")),
    ).model_dump_json().encode()
    revision = sha256(payload)
    (registration / f"{revision}.json").write_bytes(payload)
    (registration / "current").write_text(revision, encoding="ascii")

    @asset(key=["codebench", "rules_eval"], io_manager_key="train_table_io")
    def metrics() -> pd.DataFrame:
        return pd.DataFrame({"metric": ["support"], "value": [5.0]})

    @asset(key=["codebench", "rules_eval_report"], io_manager_key="train_table_io")
    def report() -> pd.DataFrame:
        return pd.DataFrame({"report_digest": [_BUNDLE_SHA]})

    rows = pd.DataFrame({"command": ["pwd", "pwd"], "source": ["z-source", "a-source"]})

    @asset(key=["test", "merged_rows"], io_manager_key="train_table_io")
    def merged() -> pd.DataFrame:
        return rows

    resources = {"train_table_io": dataset_storage_io(home, review=False, dataset_id="codebench")}

    @asset(key=["test", "merged_rows"], partitions_def=RULES_PARTITIONS, io_manager_key="train_table_io")
    def historical_merge() -> pd.DataFrame:
        return rows

    assert materialize(
        [historical_merge], instance=instance, partition_key="codebench", resources=resources,
    ).success
    archived = instance.get_latest_materialization_event(merged.key)
    assert archived is not None and archived.asset_materialization is not None
    digest = archived.asset_materialization.metadata["codebench/content_digest"].value
    rows = pd.DataFrame({"command": ["date"], "source": ["new-source"]})
    assert materialize([metrics, report, merged], instance=instance, resources=resources).success
    return digest


def _partitions(client: TestClient, key: tuple[str, str]) -> tuple[str | None, ...]:
    response = client.post("/artifacts/partitions", headers=_HEADERS, json={"asset_key": key})
    assert response.status_code == 200
    return ArtifactPartitions.model_validate_json(response.content).partitions


def _query(client: TestClient, target: tuple[tuple[str, str], str | None]) -> ArtifactJSON | ArtifactTable:
    key, partition = target
    assert partition in _partitions(client, key)
    response = client.post("/artifacts/data", headers=_HEADERS, json={
        "asset_key": key, "partition_key": partition,
    })
    assert response.status_code == 200
    assert _PRIVATE not in response.text
    assert "synthetic-private.invalid" not in response.text
    if response.json()["kind"] == "table":
        return ArtifactTable.model_validate_json(response.content)
    result = ArtifactJSON.model_validate_json(response.content)
    assert result.data_schema.source == "declared"
    schema = result.data_schema.schema_
    Draft202012Validator.check_schema(schema)
    assert _VALIDATOR(schema).is_valid(result.value), key
    return result


def _object(client: TestClient, key: tuple[str, str], partition: str | None) -> dict[str, JsonValue]:
    data = _query(client, (key, partition))
    assert isinstance(data, ArtifactJSON) and isinstance(data.value, dict)
    return data.value


def test_migrate_rule_review_controls(tmp_path: Path) -> None:
    spec = fixture_spec(tmp_path).model_copy(update={
        "train": None, "test": _split({}, 1, {"pwd": ("CAT-3", "allow")}),
    })
    DatasetRegistry(tmp_path).register(spec)
    guide = b'{"instructions":"Synthetic review","examples":[{}]}'
    previous = HistoricalRulesPolicy(
        runtime=RulesRuntime(base_url="http://synthetic-private.invalid", version="sha256:" + "a" * 64),
        prompt_guide=GuidePin(path="guide.json", sha256=sha256(guide)), categories=("CAT-3",),
        train=SplitPin(digest="b" * 64, row_count=17), test=SplitPin(digest="c" * 64, row_count=5),
        grader_model="synthetic-review", non_deny_controls=("pwd -P",),
    )
    old = HistoricalRegisteredRules(
        registration=previous, digest=sha256(previous.model_dump_json().encode()), guide=guide.decode(),
    )
    with dataset_instance(tmp_path) as instance:
        register_dataset_partitions(instance, spec)
        assert materialize(
            [_private_asset(_Example(("codebench", "rules_registration"), "codebench", old))],
            instance=instance, resources={"config_run_io_manager": ConfigRunIOManager(home=str(tmp_path))},
            partition_key="codebench",
        ).success
    version = "sha256:" + "d" * 64
    configure_rules(tmp_path, payload=None, expected_sha256=None, runtime_version=version, guide_sha256=None)
    migrated = RegisteredRules.model_validate_json(rules_policy_path(tmp_path).read_bytes())
    assert migrated.registration.runtime.version == version
    assert migrated.registration.grader_model == previous.grader_model
    assert migrated.registration.non_deny_controls == previous.non_deny_controls
    assert {"train", "test"}.isdisjoint(migrated.registration.model_dump())


def test_rules_artifact_reader(tmp_path: Path) -> None:
    guide = b'{"instructions":"SYNTHETIC_PRIVATE_GUIDE","examples":[{}]}'
    settings = HistoricalRulesPolicy(
        runtime=RulesRuntime(base_url="http://synthetic-private.invalid", version="sha256:" + "a" * 64),
        prompt_guide=GuidePin(path="guide.json", sha256=sha256(guide)), categories=("CAT-3", "CAT-4"),
        train=SplitPin(digest="b" * 64, row_count=17), test=SplitPin(digest="c" * 64, row_count=5),
        grader_model=_PRIVATE + "_GRADER", non_deny_controls=("printf " + _PRIVATE + "_CONTROL",),
    )
    legacy = settings.model_copy(update={"test": None})
    registration = _Example(("codebench", "rules_registration"), "codebench", HistoricalRegisteredRules(
        registration=legacy, digest=sha256(legacy.model_dump_json().encode()), guide=guide.decode(),
    ))
    dagster_home = tmp_path / "dagster"
    dagster_home.mkdir()
    with DagsterInstance.local_temp(str(dagster_home)) as instance:
        instance.add_dynamic_partitions("codebench_test_categories", ["CAT-3", "CAT-4", "CAT-5"])
        resources = {"config_run_io_manager": ConfigRunIOManager(home=str(tmp_path))}
        assert materialize(
            [_private_asset(registration)], instance=instance, resources=resources, partition_key="codebench",
        ).success
        examples = _examples(settings)
        pattern_example = next(item for item in examples if item.key == ("codebench", "patterns_capture"))
        alias_key = ("examples", "aliased_pattern_capture")
        alias = _private_asset(pattern_example._replace(key=alias_key))
        for partition in (None, "codebench", "CAT-3", "CAT-4"):
            assert materialize(
                [_private_asset(item) for item in examples if item.partition == partition],
                instance=instance, resources=resources, partition_key=partition,
            ).success
        archived = _materialize_parquet(tmp_path, instance)

        assert materialize([alias], instance=instance, resources=resources, partition_key="CAT-3").success
        definitions = Definitions.merge(build_definitions(tmp_path), Definitions(assets=[alias]))
        service = ArtifactDataService(DatasetArtifactCatalog(tmp_path, instance, definitions), definitions)
        with TestClient(make_dataset_api(None, None, 3000, artifacts=service), base_url=_ORIGIN) as client:
            registered = _object(client, ("codebench", "rules_registration"), "codebench")
            assert registered["registration"]["categories"] == ["CAT-3", "CAT-4"]
            finalized_settings = _object(client, ("datasets", "map_rules_finalize_config"), None)
            assert "non_deny_controls" not in finalized_settings and "grader" not in finalized_settings
            assert finalized_settings["policy"]["non_deny_controls_sha256"]
            cells = (
                (("codebench", "rules_eval"), None, "value", 5.0),
                (("codebench", "rules_eval_report"), None, "report_digest", _BUNDLE_SHA),
            )
            internal = {
                tuple(key.path) for key in (
                    sample_key("test"),
                    mapping_key(sample_scope("test")),
                )
            }
            for key in internal:
                assert instance.get_latest_materialization_event(AssetKey(key)) is not None
                assert not _partitions(client, key)
                assert client.post("/artifacts/data", headers=_HEADERS, json={
                    "asset_key": key, "partition_key": "codebench",
                }).status_code == 404
            for key, partition, column, expected in cells:
                result = _query(client, (key, partition))
                assert isinstance(result, ArtifactTable)
                assert result.page.rows[0].values[column] == expected
            for example in examples:
                if example.key not in internal:
                    _object(client, example.key, example.partition)
            patterns = _query(client, (pattern_example.key, "CAT-3"))
            renamed = _query(client, (alias_key, "CAT-3"))
            assert isinstance(patterns, ArtifactJSON) and isinstance(renamed, ArtifactJSON)
            assert renamed.data_schema == patterns.data_schema and renamed.value == patterns.value
            (pattern,) = patterns.value["requirements"]
            assert pattern["condition"] == "WHEN a"
            assert pattern["query"] == PatternQuery(prefix=("pwd",)).model_dump(mode="json")
            assert pattern["id"] == "cat-3.req-" + "a" * 20
            assert pattern["receipt"]["positive_ids"] == [f"test:{'c' * 64}:0"]
            assert '"format":"codebench-test-row"' in patterns.data_schema.model_dump_json()
            test = ("test", "merged_rows")
            current = _query(client, (test, None))
            assert isinstance(current, ArtifactTable) and current.snapshot_id != archived
            for offset, expected_source in enumerate(("z-source", "a-source")):
                response = client.post("/artifacts/data", headers=_HEADERS, json={
                    "asset_key": test, "snapshot_id": archived,
                    "query": {"offset": offset, "limit": 1},
                })
                assert response.status_code == 200
                earlier = ArtifactTable.model_validate_json(response.content)
                (row,) = earlier.page.rows
                assert earlier.snapshot_id == archived and earlier.publication_state == "stale"
                assert row.row_index == offset and row.values == {"command": "pwd", "source": expected_source}
            capture = ("codebench", "rules_capture")
            assert _partitions(client, capture) == ("CAT-3", "CAT-4")
            captured = _object(client, capture, "CAT-3")["result"]["batches"][0]["rules"]
            assert len(captured) == 2 and all("when" not in item["package"]["rule"] for item in captured)
            finalized = _object(client, ("codebench", "rules_finalize"), None)["bundle"]["rules"]
            assert len(finalized) == 3 and all("when" not in rule for rule in finalized)
            assert _object(client, capture, "CAT-4")["result"]["batches"][0]["rules"] == []
            instance.delete_dynamic_partition("codebench_test_categories", "CAT-4")
            assert _partitions(client, capture) == ("CAT-3",)
            assert client.post("/artifacts/data", headers=_HEADERS, json={
                "asset_key": capture, "partition_key": "CAT-4",
            }).status_code == 404
            assert settings.train is not None and settings.test is not None
            holdout_config = ("datasets", "map_rules_eval_config")
            legacy_eval = _LegacyEvalSettings(
                pins=LearningPins(
                    categories=settings.categories, runtime_version=settings.runtime.version,
                    guide_sha256=settings.prompt_guide.sha256, test=settings.test,
                ),
                runtime=settings.runtime, test=settings.test,
            )
            assert materialize(
                [_private_asset(_Example(holdout_config, None, legacy_eval))],
                instance=instance, resources=resources,
            ).success
            historical = _object(client, holdout_config, None)
            assert historical["test"]["row_count"] == 5
            finalize_key = ("datasets", "map_rules_finalize_config")
            prior_settings = RulesFinalizeSettings(
                policy=LearningPolicy.project(settings), runtime=settings.runtime,
                test_sources=MergeSettings(category_digests={"CAT-3": "a" * 64}),
            )
            assert materialize(
                [_private_asset(_Example(finalize_key, None, prior_settings))], instance=instance, resources=resources,
            ).success
            assert _object(client, finalize_key, None)["runtime"] == {"version": settings.runtime.version}
