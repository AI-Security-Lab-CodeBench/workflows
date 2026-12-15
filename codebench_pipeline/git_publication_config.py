from pathlib import Path
from typing import Annotated

from pydantic import Field, NonNegativeInt, model_validator

from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact

PUBLICATION_CONFIG = Path(__file__).resolve().parents[1] / "business-configs/publication"
Repository = Annotated[str, Field(pattern=r"^git@github\.com:[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+\.git$")]
Branch = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")]
RiskId = Annotated[str, Field(pattern=r"^CAT-[1-9][0-9]*\.[1-9][0-9]*$")]
Percent = Annotated[int, Field(ge=1, le=100)]


class RulesPublicationGate(ConfigArtifact):
    max_exact_match_failures: NonNegativeInt
    min_test_coverage_percent: Percent

    def require(self, *, correct: int, wrong: int, errors: int, total: int) -> None:
        if (
            total <= 0
            or min(correct, wrong, errors) < 0
            or correct + wrong + errors > total
            or wrong > self.max_exact_match_failures
            or correct * 100 < total * self.min_test_coverage_percent
        ):
            raise IntegrityError(
                f"Rules publication gate failed: {correct}/{total} exact matches "
                f"(minimum {self.min_test_coverage_percent}%), {wrong} exact match failures "
                f"(maximum {self.max_exact_match_failures}), {errors} preclassified input errors"
            )


class RulesPublicationSettings(ConfigArtifact):
    repository: Repository
    branch: Branch
    base_branch: Branch
    gate: RulesPublicationGate

    @model_validator(mode="after")
    def distinct_branches(self) -> "RulesPublicationSettings":
        if self.branch == self.base_branch:
            raise ValueError("The rules publication branch cannot be its base branch")
        return self


class DatasetPublicationSettings(ConfigArtifact):
    repository: Repository
    risk_branches: Annotated[dict[RiskId, Branch], Field(min_length=1)]
    min_coverage_per_risk_percent: Percent

    @model_validator(mode="after")
    def distinct_branches(self) -> "DatasetPublicationSettings":
        if len(set(self.risk_branches.values())) != len(self.risk_branches):
            raise ValueError("Each subrisk must have its own publication branch")
        return self
