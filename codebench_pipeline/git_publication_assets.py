from collections.abc import Callable
from dataclasses import dataclass

from dagster import (
    AssetExecutionContext,
    AssetIn,
    AssetKey,
    AutomationCondition,
    DataVersion,
    EventLogRecord,
    InputContext,
    IntMetadataValue,
    MaterializeResult,
    MetadataValue,
    Output,
    PythonObjectDagsterType,
    ResourceParam,
    TextMetadataValue,
    asset,
    input_manager,
)
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.artifact_storage_binding import text_metadata
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.config_assets import (
    ConfigRunIOManager,
    current_configuration_record,
    mapped_input,
    mapping_key,
    mapping_type,
)
from codebench_pipeline.dataset_asset_types import DATASET_PARTITIONS, RULES_TYPE
from codebench_pipeline.finalization_cache_reuse import materialization_attempt_succeeded
from codebench_pipeline.git_publication import GitPublisher
from codebench_pipeline.git_publication_config import (
    PUBLICATION_CONFIG,
    DatasetPublicationSettings,
    RulesPublicationSettings,
)
from codebench_pipeline.git_publication_dataset import DatasetReleaseReceipt, dataset_branch_files
from codebench_pipeline.guarded_publication_certain import (
    CERTAIN_RELEASE_IO,
    RECEIPT,
    CertainReleaseIO,
    inspect_certain_release,
)
from codebench_pipeline.input_provenance import current_materialization, input_materialization
from codebench_pipeline.object_store import sha256
from codebench_pipeline.release_stage_settings import PublicationTaxonomy
from codebench_pipeline.rules_artifacts import FinalizedRules
from codebench_pipeline.rules_sample_assets import current_merge_digest
from codebench_pipeline.rules_settings import RULES_EVALUATION_GROUP
from codebench_pipeline.storage import IntegrityError, fingerprint

RULES_RELEASE_KEY = AssetKey(["codebench", "rules_release"])
DATASET_RELEASE_KEY = AssetKey(["datasets", "dataset_release"])
RULES_PUBLISH_SCOPE = "rules_publish"
DATASET_PUBLISH_SCOPE = "dataset_publish"
RULES_PUBLISH_KEY = AssetKey(["codebench", RULES_PUBLISH_SCOPE])
DATASET_PUBLISH_KEY = AssetKey(["datasets", DATASET_PUBLISH_SCOPE])
DATASET_PUBLICATION_GROUP = "dataset_publication"
RULES_PUBLICATION_POLICY = AssetKey(["datasets", "rules_publication_policy"])
DATASET_PUBLICATION_POLICY = AssetKey(["datasets", "dataset_publication_policy"])


class DatasetPublicationMapping(DatasetPublicationSettings):
    taxonomy: PublicationTaxonomy


@asset(
    key=RULES_PUBLICATION_POLICY, group_name="configuration",
    io_manager_key="config_run_io_manager", dagster_type=mapping_type(RulesPublicationSettings),
)
def rules_publication_policy() -> Output[RulesPublicationSettings]:
    settings = RulesPublicationSettings.model_validate_json((PUBLICATION_CONFIG / "rules.json").read_bytes())
    return Output(settings, data_version=DataVersion(fingerprint(settings.model_dump_json())))


@asset(
    key=DATASET_PUBLICATION_POLICY, group_name="configuration",
    io_manager_key="config_run_io_manager", dagster_type=mapping_type(DatasetPublicationSettings),
)
def dataset_publication_policy() -> Output[DatasetPublicationSettings]:
    settings = DatasetPublicationSettings.model_validate_json((PUBLICATION_CONFIG / "dataset.json").read_bytes())
    return Output(settings, data_version=DataVersion(fingerprint(settings.model_dump_json())))


@asset(
    key=mapping_key(RULES_PUBLISH_SCOPE), group_name=RULES_EVALUATION_GROUP,
    io_manager_key="config_run_io_manager", dagster_type=mapping_type(RulesPublicationSettings),
    automation_condition=AutomationCondition.eager(),
    ins={"policy": AssetIn(key=RULES_PUBLICATION_POLICY, dagster_type=mapping_type(RulesPublicationSettings))},
)
def rules_publication_config(policy: RulesPublicationSettings) -> Output[RulesPublicationSettings]:
    return Output(policy, data_version=DataVersion(fingerprint(policy.model_dump_json())))


@asset(
    key=mapping_key(DATASET_PUBLISH_SCOPE), group_name=DATASET_PUBLICATION_GROUP,
    partitions_def=DATASET_PARTITIONS, io_manager_key="config_run_io_manager",
    dagster_type=mapping_type(DatasetPublicationMapping),
    automation_condition=AutomationCondition.eager(),
    ins={
        "category_rules": AssetIn(key=AssetKey(["datasets", "category_rules"]), dagster_type=RULES_TYPE),
        "policy": AssetIn(key=DATASET_PUBLICATION_POLICY, dagster_type=mapping_type(DatasetPublicationSettings)),
    },
)
def dataset_publication_config(
    category_rules: CategoryRules, policy: DatasetPublicationSettings,
) -> Output[DatasetPublicationMapping]:
    taxonomy = PublicationTaxonomy.from_rules(category_rules)
    if policy.risk_branches.keys() != {risk.id for risk in taxonomy.risks}:
        raise IntegrityError("Configured publication branches do not match the category taxonomy")
    mapping = DatasetPublicationMapping(
        repository=policy.repository, risk_branches=policy.risk_branches,
        min_coverage_per_risk_percent=policy.min_coverage_per_risk_percent, taxonomy=taxonomy,
    )
    return Output(mapping, data_version=DataVersion(fingerprint(mapping.model_dump_json())))


def _integer(record: EventLogRecord, name: str) -> int:
    asset = record.asset_materialization
    value = None if asset is None else asset.metadata.get(name)
    if not isinstance(value, IntMetadataValue) or value.value is None:
        raise IntegrityError(f"Rules release is missing the replay metric {name}")
    return value.value


@asset(
    key=RULES_PUBLISH_KEY, group_name=RULES_EVALUATION_GROUP, automation_condition=AutomationCondition.eager(),
    ins={
        "release": AssetIn(key=RULES_RELEASE_KEY, dagster_type=mapping_type(FinalizedRules)),
        "settings": mapped_input(RULES_PUBLISH_SCOPE, RulesPublicationSettings),
    },
)
def rules_publish(
    context: AssetExecutionContext, release: FinalizedRules, settings: RulesPublicationSettings,
    git_publisher: ResourceParam[GitPublisher], config_run_io_manager: ResourceParam[ConfigRunIOManager],
) -> MaterializeResult[None]:
    event = current_configuration_record(context.instance, RULES_RELEASE_KEY, None)
    if release != config_run_io_manager.materialized_scope(event, FinalizedRules):
        raise IntegrityError("Rules publication input differs from the current release")
    metadata = event.asset_materialization
    if (
        metadata is None or metadata.metadata.get("bundle digest") != TextMetadataValue(release.bundle_sha256)
        or metadata.metadata.get("Test digest") != TextMetadataValue(release.pins.test.digest)
        or _integer(event, "Test rows") != release.pins.test.row_count
        or not release.packages
    ):
        raise IntegrityError("Rules publication needs the reviewed package bundle and its exact test receipt")
    correct = _integer(event, "Exact matches")
    wrong = _integer(event, "Wrong matches")
    total = release.pins.test.row_count
    settings.gate.require(correct=correct, wrong=wrong, errors=_integer(event, "Evaluator errors"), total=total)

    def require_current() -> None:
        if (
            current_materialization(context.instance, RULES_RELEASE_KEY, None) != event
            or current_merge_digest(context.instance, "test") != release.pins.test.digest
        ):
            raise IntegrityError("The rules release or its full test merge changed")

    require_current()
    files = {
        "rules/bundle.json": release.bundle.model_dump_json().encode(),
        "rules/packages.json": (
            "[\n" + ",\n".join(package.model_dump_json(indent=2) for package in release.packages) + "\n]\n"
        ).encode(),
    }
    commits = git_publisher(settings.repository, {settings.branch: files}, "Publish reviewed BashGuard rules",
                            require_current, base_branch=settings.base_branch)
    return MaterializeResult(value=None, data_version=DataVersion(fingerprint(dict[str, JsonValue](commits))), metadata={
        "commits": MetadataValue.json(commits), "release_run": event.run_id,
        "exact_matches": correct, "wrong_matches": wrong, "test_rows": total,
        "test_coverage": correct / total, "bundle_digest": release.bundle_sha256,
    })


@dataclass(frozen=True)
class CategoryPublicationInput:
    event: EventLogRecord
    digest: str
    target: int
    csv: bytes
    receipt: DatasetReleaseReceipt
    require_current: Callable[[], None]


_CATEGORY_INPUT_TYPE = PythonObjectDagsterType(CategoryPublicationInput, name="CategoryPublicationInput")


@input_manager(required_resource_keys={CERTAIN_RELEASE_IO})
def category_publication_input(context: InputContext) -> CategoryPublicationInput:
    reader: CertainReleaseIO = context.resources.certain_release_io
    event = input_materialization(context)
    if (
        event is None or (digest := text_metadata(event, RECEIPT)) is None
        or not materialization_attempt_succeeded(
            context.instance, event, output_name="result", retry_number="native",
            manager_keys=frozenset({CERTAIN_RELEASE_IO}),
        )
    ):
        raise IntegrityError("Category publication requires a successful guarded release")
    reader.load_input(context)
    manager = reader.manager
    run_id = context.step_context.run_id
    partition = context.asset_partition_key
    registered = manager.run_configuration(run_id, partition)
    reference = manager.input_reference(context)
    prefix = f"releases/{registered.dataset_id}/dataset/{event.run_id}"
    store = manager.object_store()
    csv = store.read(f"{prefix}/commands.csv")
    body = store.read(f"{prefix}/proposal-manifest.json")
    if sha256(body) != digest:
        raise IntegrityError("Category release manifest changed during publication")
    manifest = TypeAdapter(dict[str, JsonValue]).validate_json(body)
    if manifest["csv_sha256"] != sha256(csv) or manifest["mapping_digest"] != registered.release_config().digest:
        raise IntegrityError("Category publication CSV or policy differs from its guarded release")

    def require_current() -> None:
        if (
            current_materialization(context.instance, DATASET_RELEASE_KEY, partition) != event
            or manager.run_configuration(run_id, partition).registration_digest != registered.registration_digest
            or inspect_certain_release(
                manager, registered.registration_digest, manager.review_store, registered.dataset_id,
                event, reference, digest,
            ).publication_state != "published"
        ):
            raise IntegrityError("The guarded category release is no longer current")

    return CategoryPublicationInput(
        event, digest, registered.release_config().limit_per_risk, csv,
        DatasetReleaseReceipt.model_validate_json(body), require_current,
    )


@asset(
    key=DATASET_PUBLISH_KEY, group_name=DATASET_PUBLICATION_GROUP, partitions_def=DATASET_PARTITIONS,
    automation_condition=AutomationCondition.eager(),
    ins={
        "release": AssetIn(
            key=DATASET_RELEASE_KEY, input_manager_key="category_publication_input", dagster_type=_CATEGORY_INPUT_TYPE,
        ),
        "settings": mapped_input(DATASET_PUBLISH_SCOPE, DatasetPublicationMapping),
    },
)
def dataset_publish(
    context: AssetExecutionContext, release: CategoryPublicationInput, settings: DatasetPublicationMapping,
    git_publisher: ResourceParam[GitPublisher],
) -> MaterializeResult[None]:
    if settings.taxonomy.category_id != context.partition_key:
        raise IntegrityError("Publication taxonomy does not match the category partition")
    release.require_current()
    files, counts = dataset_branch_files(
        release.csv, release.receipt, settings=settings, category=settings.taxonomy.canonical,
        risks={risk.id: risk.canonical for risk in settings.taxonomy.risks}, target=release.target,
    )
    commits = git_publisher(settings.repository, files, f"Publish {context.partition_key} crawl test data",
                            release.require_current)
    return MaterializeResult(value=None, data_version=DataVersion(fingerprint(dict[str, JsonValue](commits))), metadata={
        "commits": MetadataValue.json(commits), "release_run": release.event.run_id,
        "release_digest": release.digest, "counts": MetadataValue.json(counts),
        "target_per_risk": release.target,
    })
