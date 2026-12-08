"""Reviewed CLI selectors for labeling admission, independent of rule capture."""

from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import Field, JsonValue, model_validator

from codebench_pipeline.typed_config import ConfigArtifact

Program = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.+-]{0,63}$")]
Selector = Annotated[str, Field(pattern=r"^(?:\*|[A-Za-z][A-Za-z0-9_.+-]*(?: [A-Za-z][A-Za-z0-9_.+-]*){0,5})$")]
Option = Annotated[str, Field(pattern=r"^(?:-[a-zA-Z0-9]|--[a-zA-Z0-9][a-zA-Z0-9-]*)$")]
Family = Annotated[str, Field(pattern=r"^CAT-[1-9]\d*\.[1-9]\d*$")]


class OperationReference(ConfigArtifact):
    source: Annotated[str, Field(pattern=r"^https://[^?#\s]+/?(?:#[^\s]+)?$")]
    families: list[Family] = Field(default_factory=list)
    canonical: Selector | None = Field(default=None, exclude_if=lambda value: value is None)
    ambiguous: bool = Field(default=False, exclude_if=lambda value: not value)
    unreviewed: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def public_reference(self) -> Self:
        url = urlsplit(self.source)
        if not url.hostname or url.username or url.password or url.port is not None:
            raise ValueError("An operation reference requires an HTTPS publisher URL")
        if len(set(self.families)) != len(self.families):
            raise ValueError("Operation reference families must be distinct")
        if (self.ambiguous and self.unreviewed) or ((self.ambiguous or self.unreviewed) and self.families):
            raise ValueError("An unresolved operation cannot assign a family or multiple review states")
        return self

    @property
    def unrelated(self) -> bool:
        return not (self.families or self.ambiguous or self.unreviewed)


class CLIReference(ConfigArtifact):
    switches: list[Option] = Field(default_factory=list)
    values: list[Option] = Field(default_factory=list)
    operations: Annotated[dict[Selector, OperationReference], Field(min_length=1, max_length=30_000)]

    @model_validator(mode="after")
    def unambiguous_options(self) -> Self:
        options = (*self.switches, *self.values)
        if len(set(options)) != len(options):
            raise ValueError("A CLI option must have one declared arity")
        if "*" in self.operations and (
            len(self.operations) != 1 or not self.operations["*"].unrelated
            or self.operations["*"].canonical is not None
        ):
            raise ValueError("Only a fully unrelated CLI can use the whole-program selector")
        for operation in self.operations.values():
            if operation.canonical is None:
                continue
            target = self.operations.get(operation.canonical)
            if (operation.canonical == "*" or target is None or target.canonical is not None
                    or set(operation.families) != set(target.families) or operation.ambiguous != target.ambiguous
                    or operation.unreviewed != target.unreviewed):
                raise ValueError("An alias must refer directly to a canonical operation with the same classification")
        return self


class LabelingOperationCatalog(ConfigArtifact):
    revision: Annotated[str, Field(min_length=1, max_length=80)]
    programs: Annotated[dict[Program, CLIReference], Field(min_length=1, max_length=128)]

    def native_selectors(self) -> dict[str, JsonValue]:
        return {
            program: {
                "switches": list(cli.switches),
                "values": list(cli.values),
                "selectors": list(cli.operations),
                "unrelated": [selector for selector, operation in cli.operations.items() if operation.unrelated],
            }
            for program, cli in self.programs.items()
        }
