from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

Branch = Literal["dataset", "documentation", "keenable"]
CRAWL_GROUP: Final = "test_dataset_crawl"
AUDIT_GROUP: Final = f"{CRAWL_GROUP}/audit"


@dataclass(frozen=True, slots=True)
class CollectionBranch:
    namespace: Branch
    group: str
    job: str
    capture: str | None = None
    index: str | None = None

    @property
    def terminal(self) -> str:
        return stage_name("command_candidates", self.namespace)

    @property
    def declared_stages(self) -> tuple[str, ...]:
        return tuple(name for name in (self.index, self.capture, "command_candidates") if name is not None)


COLLECTION_BRANCHES: Final = (
    CollectionBranch(
        "dataset",
        f"{CRAWL_GROUP}/collection/existing_datasets",
        "build_existing_datasets",
        "capture_corpus_files",
        "enumerate_corpus_files",
    ),
    CollectionBranch(
        "documentation",
        f"{CRAWL_GROUP}/collection/documentation",
        "build_documentation",
        "capture_documentation",
    ),
    CollectionBranch(
        "keenable",
        f"{CRAWL_GROUP}/collection/keenable",
        "build_keenable",
    ),
)

BRANCH_BY_NAMESPACE: Final = {branch.namespace: branch for branch in COLLECTION_BRANCHES}
DECLARED_SOURCE_STAGES: Final = frozenset(
    name for branch in COLLECTION_BRANCHES for name in branch.declared_stages
)


HISTORICAL_PROCESSING_STAGES = (
    "human_review_queue",
    "human_review_decisions",
    "screened_commands",
    "source_catalog",
    "source_documents",
    "document_adapters",
    "documentation/source_catalog",
    "documentation/source_documents",
    "documentation/document_adapters",
    "keenable/source_catalog",
    "keenable/source_documents",
    "keenable/document_adapters",
    "keenable/discover_use_cases",
    "keenable/capture_origin_pages",
    "labeling_documentation",
    "semantic_evidence",
    "human_review_snapshot",
    "merged_proposed_annotations",
    "documentation/filtered_commands",
    "documentation/labeling_documentation",
    "documentation/proposed_annotations",
)
FINALIZATION_GROUPS: Final = {
    "merged_command_candidates": f"{CRAWL_GROUP}/filtering",
    "filtered_commands": f"{CRAWL_GROUP}/filtering",
    "deduplicated_commands": f"{CRAWL_GROUP}/filtering",
    "reranked_commands": f"{CRAWL_GROUP}/labeling",
    "labeling_attempts": f"{CRAWL_GROUP}/labeling",
    "proposed_annotations": f"{CRAWL_GROUP}/labeling",
    "labeling_failures": AUDIT_GROUP,
    "deduplicated_annotations": f"{CRAWL_GROUP}/finalization",
    "category_eligible_annotations": f"{CRAWL_GROUP}/finalization",
    # Historical storage receipts still identify these finalization stages.
    "human_review_queue": f"{CRAWL_GROUP}/finalization",
    "human_review_decisions": f"{CRAWL_GROUP}/finalization",
    "dataset_release": f"{CRAWL_GROUP}/finalization",
}
FINALIZATION_STAGES = tuple(FINALIZATION_GROUPS)


def stage_name(stage: str, branch: Branch = "dataset") -> str:
    if stage == "category_rules" or branch == "dataset":
        return stage
    return f"{branch}/{stage}"


def asset_path(stage: str, branch: Branch = "dataset") -> list[str]:
    return ["datasets", *stage_name(stage, branch).split("/")]


def stage_branch(stage: str) -> Branch:
    return asset_branch(("datasets", *stage.split("/")))


def asset_branch(path: Sequence[str]) -> Branch:
    if len(path) == 3 and path[0] == "datasets":
        for branch in COLLECTION_BRANCHES[1:]:
            if path[1] == branch.namespace:
                return branch.namespace
    if len(path) == 2 and path[0] == "datasets":
        return "dataset"
    raise ValueError("Unknown dataset branch asset")


def annotation_stage_id(branch: Branch) -> str:
    return "documentation_annotations" if branch == "documentation" else "annotations"


def automatic_stage_id(branch: Branch) -> str:
    return "documentation_automatic" if branch == "documentation" else "automatic"
