import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict, overload

from dagster import AssetKey, DagsterRunStatus, RunsFilter
from pydantic import TypeAdapter

from codebench_pipeline.config_assets import (
    GLOBAL_CONFIG,
    ConfigRunIOManager,
    current_configuration_record,
    mapping_key,
    rules_policy_path,
)
from codebench_pipeline.dataset_branches import HISTORICAL_PROCESSING_STAGES
from codebench_pipeline.dataset_config import load_build_config
from codebench_pipeline.dataset_dependencies import KNOWN_STAGES
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration, run_registered
from codebench_pipeline.definitions import DEFAULT_HOME, build_definitions, dataset_run_config
from codebench_pipeline.guarded_publication_controls import Action
from codebench_pipeline.guarded_publication_runtime import preview_proposal, update_publication_control
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_registration_config import (
    HistoricalRegisteredRules,
    RegisteredRules,
    RulesPolicy,
    read_rules_guide,
)
from codebench_pipeline.rules_release_import import MAX_IMPORT_BYTES, RulesReleaseImports
from codebench_pipeline.rules_settings import RULES_REGISTRATION
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.stage_configuration import stage_configs
from codebench_pipeline.storage import IntegrityError, exclusive
from codebench_pipeline.train_assets import register_dataset_partitions
from codebench_pipeline.train_config import SplitSections
from codebench_pipeline.viewer import launch_ui, preview_asset


class ConfigurationRefresh(TypedDict):
    dataset: str
    configuration_run_id: str
    status: Literal["configuration_refreshed"]
    next: str


def execute_build(
    config: Path, home: Path, *, prepare_only: bool = False, force: bool = False
) -> ConfigurationRefresh | dict[str, bool]:
    spec = load_build_config(config, home)
    DatasetRegistry(home).register(spec)
    return execute_registered_build(spec.dataset_id, home, prepare_only=prepare_only, force=force)


@overload
def execute_registered_build(
    dataset_id: str, home: Path, *, prepare_only: bool = False, force: Literal[False] = False
) -> ConfigurationRefresh: ...


@overload
def execute_registered_build(
    dataset_id: str, home: Path, *, prepare_only: bool = False, force: Literal[True]
) -> dict[str, bool]: ...


@overload
def execute_registered_build(
    dataset_id: str, home: Path, *, prepare_only: bool = False, force: bool
) -> ConfigurationRefresh | dict[str, bool]: ...


def execute_registered_build(
    dataset_id: str, home: Path, *, prepare_only: bool = False, force: bool = False
) -> ConfigurationRefresh | dict[str, bool]:
    if not force:
        receipt: ConfigurationRefresh = {
            "dataset": dataset_id,
            "configuration_run_id": refresh_registered_configuration(dataset_id, home),
            "status": "configuration_refreshed",
            "next": "Check the partition's assets and dataset_build_requests sensor in Dagster.",
        }
        print(json.dumps(receipt))
        return receipt
    outcome = run_registered(dataset_id, home, prepare_only=prepare_only)
    print(outcome.model_dump_json())
    return outcome.cache_hits


def configure_rules(
    home: Path, *,
    payload: bytes | None, expected_sha256: str | None, runtime_version: str | None, guide_sha256: str | None,
) -> str:
    """Approve a rules-only policy and refresh only the CodeBench global configuration."""
    registry = DatasetRegistry(home)
    path = rules_policy_path(home)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive(path.with_suffix(".lock")), dataset_instance(home) as instance:
        revision = registry.current_revision(CODEBENCH_DATASET_ID)
        spec = registry.get_snapshot(CODEBENCH_DATASET_ID, revision=revision)
        if payload is None:
            manager = ConfigRunIOManager(home=str(home))
            record = current_configuration_record(instance, RULES_REGISTRATION, CODEBENCH_DATASET_ID)
            historical = manager.materialized_scope(record, HistoricalRegisteredRules)
            previous = historical.registration
            # Migrate all approved controls and model settings; only the old split pins are obsolete.
            policy = RulesPolicy.model_validate(previous.model_dump(exclude={"train", "test"}))
            policy = policy.model_copy(update={
                "runtime": previous.runtime.model_copy(update={"version": runtime_version or previous.runtime.version}),
                "prompt_guide": previous.prompt_guide.model_copy(
                    update={"sha256": guide_sha256 or previous.prompt_guide.sha256}
                ),
            })
            payload = policy.model_dump_json().encode()
            approved = RegisteredRules.approve(
                payload, sha256(payload), historical.guide if guide_sha256 is None else read_rules_guide(),
                saved_library=historical.snippet_library,
            )
            if path.exists() and RegisteredRules.model_validate_json(manager.read_private(path)) != approved:
                raise IntegrityError("An approved rules policy already exists; use --config to replace it")
        else:
            assert expected_sha256 is not None
            approved = RegisteredRules.approve(payload, expected_sha256, read_rules_guide())
        categories = spec.test.sources_by_category() if spec.test is not None else {}
        if missing := set(approved.registration.categories) - categories.keys():
            raise IntegrityError(f"No pinned test sources configured for: {', '.join(sorted(missing))}")
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            ConfigRunIOManager.write_private(staged, approved.model_dump_json().encode(), exclusive=True)
            os.replace(staged, path)
        result = build_definitions(home).resolve_job_def("refresh_dataset_configuration").execute_in_process(
            instance=instance, partition_key=spec.rules.category_id, asset_selection=[GLOBAL_CONFIG],
            run_config={"ops": {"datasets__global_config": {"config": {
                "expected_revision": revision, "expected_rules_digest": approved.digest,
            }}}},
        )
        return result.run_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build category-configured datasets as typed DataFrame assets."
    )
    subcommands = parser.add_subparsers(dest="action", required=True)
    splits = subcommands.add_parser(
        "configure-splits", help="Replace both split sections from JSON on stdin."
    )
    split_jobs = {
        "train-load": "load_train_category",
        "train-merge": "merge_train_data",
        "test-load": "load_test_category",
        "test-merge": "merge_test_data",
        "full-dataset": "build_full_dataset",
    }
    registration = subcommands.add_parser("rules-register", help="Approve rules policy in global configuration.")
    registration.add_argument("--home", type=Path, default=DEFAULT_HOME)
    policy = registration.add_mutually_exclusive_group(required=True)
    policy.add_argument(
        "--config", help="Read a hash-pinned policy from a path or stdin (-), including the test seed budget.",
    )
    policy.add_argument("--migrate", action="store_true", help="Migrate the last successful legacy rules registration.")
    registration.add_argument("--sha256", help="Expected SHA-256 of the private policy bytes supplied with --config.")
    registration.add_argument("--runtime-version", help="Replacement evaluator version during --migrate.")
    registration.add_argument("--guide-sha256", help="Approve the packaged guide checksum during --migrate.")
    rules_jobs = {
        "rules-sample-test": "sample_rules_test",
        "patterns-capture": "capture_patterns",
        "rules-construct": "construct_rules",
        "rules-finalize": "learn_rules",
        "rules-learn": "learn_rules",
        "rules-eval": "evaluate_rules",
        "rules-release": "release_rules",
    }
    for name in rules_jobs:
        command = subcommands.add_parser(name, help="Run a manual Bashguard rules job.")
        command.add_argument("--home", type=Path, default=DEFAULT_HOME)
        if name in {"patterns-capture", "rules-construct"}:
            command.add_argument("--category", required=True, help="Selected test category partition.")
        if name == "rules-release":
            command.add_argument("--artifact", help="Reviewed private release JSON from a path or stdin (-).")
            command.add_argument("--sha256", help="Expected SHA-256 of the private release.")
            command.add_argument("--evaluator-sha256", help="Expected SHA-256 of the app's packaged BashGuard evaluator.")
    split_commands = {
        "configure-splits": splits,
        **{name: subcommands.add_parser(name) for name in split_jobs},
    }
    for name, command in split_commands.items():
        command.add_argument("--home", type=Path, default=DEFAULT_HOME)
        command.add_argument("--dataset", choices=(CODEBENCH_DATASET_ID,), default=CODEBENCH_DATASET_ID)
        if name.endswith("-load"):
            command.add_argument("--category", required=True, help="Category partition, e.g. CAT-3")
            command.add_argument(
                "--stats-only", action="store_true", help="Compute stats from persisted rows."
            )
    for name in ("stages", "through", "check-idle"):
        command = subcommands.add_parser(name)
        command.add_argument("--home", type=Path, default=DEFAULT_HOME)
        if name == "through":
            command.add_argument("--dataset", required=True)
            command.add_argument("--stage", required=True)
    for action in ("build", "register", "validate", "inspect-config"):
        sub = subcommands.add_parser(
            action,
            help="Record the partition configuration for native Dagster automation."
            if action == "build"
            else None,
        )
        if action == "build":
            sub.add_argument(
                "--force",
                action="store_true",
                help="Run the full named Dagster job synchronously, bypassing incremental automation.",
            )
            sub.add_argument(
                "--prepare-only",
                action="store_true",
                help="With --force, materialize collection and filtering without labeling or review.",
            )
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--config", type=Path)
            source.add_argument("--dataset", help="Use the registered configuration without replacing it.")
        else:
            sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--home", type=Path, default=DEFAULT_HOME)
        if action == "inspect-config":
            sub.add_argument("--stage", required=True, choices=sorted(KNOWN_STAGES))
    ui = subcommands.add_parser("ui", help="Open the UI using the same home as dataset builds.")
    ui.add_argument("--home", type=Path, default=DEFAULT_HOME)
    ui.add_argument("--port", type=int, default=3000)
    show = subcommands.add_parser("show", help="Read a stored asset without running pipeline stages.")
    show.add_argument("--home", type=Path, default=DEFAULT_HOME)
    show.add_argument("--dataset", required=True)
    show.add_argument(
        "--stage", choices=(*sorted(KNOWN_STAGES), *HISTORICAL_PROCESSING_STAGES), default="dataset_release"
    )
    show.add_argument("--limit", type=int, default=5)
    for name in ("preview-release", "hold-release", "clear-release-hold", "attest-release", "revoke-release"):
        control = subcommands.add_parser(name)
        control.add_argument("--dataset", required=True)
        control.add_argument("--home", type=Path, default=DEFAULT_HOME)
        if name in {"attest-release", "revoke-release"}:
            control.add_argument("--proposal", required=True)
    args = parser.parse_args()
    if args.action == "rules-register":
        if args.migrate:
            if args.sha256 is not None:
                registration.error("--sha256 requires --config")
            payload = None
        else:
            if args.sha256 is None or args.runtime_version is not None or args.guide_sha256 is not None:
                registration.error("--config requires --sha256 and does not accept migration overrides")
            payload = sys.stdin.buffer.read() if args.config == "-" else Path(args.config).read_bytes()
        run_id = configure_rules(
            args.home, payload=payload, expected_sha256=args.sha256,
            runtime_version=args.runtime_version, guide_sha256=args.guide_sha256,
        )
        print(json.dumps({"dataset": CODEBENCH_DATASET_ID, "configuration_run_id": run_id}))
        return
    if args.action in rules_jobs:
        job_name = rules_jobs[args.action]
        partition = getattr(args, "category", None)
        run_config = None
        if args.action == "rules-release" and any((args.artifact, args.sha256, args.evaluator_sha256)):
            if not all((args.artifact, args.sha256, args.evaluator_sha256)):
                parser.error("rules-release import requires --artifact, --sha256 and --evaluator-sha256")
            if args.artifact == "-":
                payload = sys.stdin.buffer.read(MAX_IMPORT_BYTES + 1)
            else:
                with Path(args.artifact).open("rb") as stream:
                    payload = stream.read(MAX_IMPORT_BYTES + 1)
            RulesReleaseImports.for_home(args.home).stage(args.sha256, payload)
            run_config = {"ops": {"codebench__rules_release": {"config": {
                "artifact_sha256": args.sha256, "evaluator_sha256": args.evaluator_sha256,
            }}}}
        job = build_definitions(args.home).resolve_job_def(job_name)
        with dataset_instance(args.home) as instance:
            result = job.execute_in_process(instance=instance, partition_key=partition, run_config=run_config)
        print(json.dumps({"job": job_name, "partition": partition, "run_id": result.run_id}))
        return
    if args.action == "configure-splits":
        sections = SplitSections.model_validate_json(sys.stdin.buffer.read())
        registry = DatasetRegistry(args.home)
        spec = registry.get(CODEBENCH_DATASET_ID).model_copy(
            update={"train": sections.train, "test": sections.test}
        )
        registry.register(spec)
        with dataset_instance(args.home) as instance:
            register_dataset_partitions(instance, spec)
            job = build_definitions(args.home).resolve_job_def("refresh_dataset_configuration")
            result = job.execute_in_process(
                instance=instance, partition_key=spec.rules.category_id, asset_selection=[GLOBAL_CONFIG]
            )
        print(json.dumps({"dataset": spec.dataset_id, "configuration_run_id": result.run_id}))
        return
    if args.action in split_jobs:
        category_job = args.action.endswith("-load")
        partition = str(args.category) if category_job else None
        job_name = split_jobs[args.action]
        job = build_definitions(args.home).resolve_job_def(job_name)
        with dataset_instance(args.home) as instance:
            split = args.action.split("-", 1)[0]
            selection = (
                [mapping_key(f"{split}_counts"), AssetKey([split, "stats"])]
                if category_job and args.stats_only
                else None
            )
            result = job.execute_in_process(
                instance=instance, partition_key=partition, asset_selection=selection
            )
        print(json.dumps({"job": job_name, "partition": partition, "run_id": result.run_id}))
        return
    if args.action == "check-idle":
        finished = {DagsterRunStatus.SUCCESS, DagsterRunStatus.FAILURE, DagsterRunStatus.CANCELED}
        with dataset_instance(args.home) as instance:
            if instance.get_runs_count(
                filters=RunsFilter(statuses=[s for s in DagsterRunStatus if s not in finished])
            ):
                raise SystemExit("Drain active and queued Dagster runs before replacing the application.")
        return
    if args.action in {"stages", "through"}:
        home = args.home
        definitions = build_definitions(home)
        job = definitions.resolve_job_def("build_dataset")
        available = set(job.asset_layer.executable_asset_keys)
        if args.action == "stages":
            for key in sorted(key.to_user_string() for key in available):
                print(key)
            return
        target = AssetKey.from_user_string(args.stage)
        if target not in available:
            parser.error("Unknown build stage; use a full key from python3 scripts/stack.py stages")
        selected = (
            {target} | set(definitions.resolve_asset_graph().get_ancestor_asset_keys(target))
        ) & available
        spec = DatasetRegistry(home).get(args.dataset)
        with dataset_instance(home) as instance:
            result = job.execute_in_process(
                instance=instance,
                partition_key=spec.rules.category_id,
                asset_selection=list(selected),
                run_config=dataset_run_config(spec),
            )
        print(json.dumps({"run_id": result.run_id, "through": args.stage}))
        return
    if args.action == "build" and args.prepare_only and not args.force:
        parser.error("--prepare-only requires --force")
    home = Path(args.home).resolve()
    if args.action == "preview-release":
        with dataset_instance(home) as instance:
            proposal, path = preview_proposal(home, instance, args.dataset)
        print(json.dumps({"proposal": proposal, "preview": str(path)}))
        return
    controls: dict[str, Action] = {
        "hold-release": "hold",
        "clear-release-hold": "clear",
        "attest-release": "attest",
        "revoke-release": "revoke",
    }
    if args.action in controls:
        action = controls[args.action]
        proposal = (
            TypeAdapter(Digest).validate_python(args.proposal) if action in {"attest", "revoke"} else ""
        )
        with dataset_instance(home) as instance:
            update_publication_control(home, instance, args.dataset, action, proposal)
        print(json.dumps({"dataset": args.dataset, "action": action, "proposal": proposal}))
        return
    if args.action == "ui":
        launch_ui(home, int(args.port))
        return
    if args.action == "show":
        print(
            json.dumps(
                preview_asset(home, str(args.dataset), str(args.stage), int(args.limit)),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.action == "build" and args.dataset is not None:
        execute_registered_build(str(args.dataset), home, prepare_only=args.prepare_only, force=args.force)
        return
    config = Path(args.config).resolve()
    if args.action == "build":
        execute_build(config, home, prepare_only=args.prepare_only, force=args.force)
    else:
        spec = load_build_config(config, home)
        if args.action == "inspect-config":
            configs = stage_configs(spec)
            stage = str(args.stage)
            view = {"stage": stage, "settings": configs[stage].model_dump(mode="json")}
            print(json.dumps(view, ensure_ascii=False, indent=2))
            return
        if args.action == "register":
            DatasetRegistry(home).register(spec)
            with dataset_instance(home) as instance:
                register_dataset_partitions(instance, spec)
        print(json.dumps({"valid": True, "dataset": spec.dataset_id, "category": spec.rules.category_id}))


if __name__ == "__main__":
    main()
