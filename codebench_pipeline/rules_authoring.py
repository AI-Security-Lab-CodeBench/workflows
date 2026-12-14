from typing import Literal, Self

from pydantic import Field, model_validator

from codebench_pipeline.rules_contracts import Diagnostic
from codebench_pipeline.typed_config import ConfigArtifact


class AuthoringRow(ConfigArtifact):
    row_id: str | None = Field(default=None, min_length=1, max_length=256)
    fixture: str | None = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def one_source(self) -> Self:
        if (self.row_id is None) == (self.fixture is None):
            raise ValueError("Provide exactly one witness row ID or synthetic fixture")
        return self


class InspectInput(ConfigArtifact):
    row: AuthoringRow
    path: str = Field(default="tree", max_length=1024)


type PreviewScope = Literal["ast", "simple"]


class PreviewInput(ConfigArtifact):
    scope: PreviewScope = "ast"
    when: str = Field(min_length=1, max_length=8192)
    rows: tuple[AuthoringRow, ...] = Field(min_length=1, max_length=4)


type TreeValue = str | int | bool | None


class TreeChild(ConfigArtifact):
    path: str
    kind: str


class TreeField(ConfigArtifact):
    name: str
    type: str
    value: TreeValue
    children: tuple[TreeChild, ...] = ()


class Inspection(ConfigArtifact):
    version: Literal[1, 2, 3, 4]
    path: str
    type: str
    kind: str
    fields: tuple[TreeField, ...]


class InspectionResponse(ConfigArtifact):
    runtime_version: str
    id: str
    inspection: Inspection


class TreeRead(ConfigArtifact):
    node_path: str
    field: str
    value: TreeValue


class Clause(ConfigArtifact):
    line: int
    column: int
    result: Literal["true", "false", "unknown", "not_evaluated"]
    path: str | None = None


class PredicateResult(ConfigArtifact):
    status: Literal["match", "no_match", "insufficient"]
    reads: tuple[TreeRead, ...]
    clauses: tuple[Clause, ...]
    reads_truncated: bool


class PreviewRow(ConfigArtifact):
    id: str
    result: PredicateResult | None = None
    error: Diagnostic | None = None

    @model_validator(mode="after")
    def one_outcome(self) -> Self:
        if (self.result is None) == (self.error is None):
            raise ValueError("Expected one native preview outcome")
        return self


class PredicatePreview(ConfigArtifact):
    runtime_version: str
    results: tuple[PreviewRow, ...]
    same_logical_tree: bool
