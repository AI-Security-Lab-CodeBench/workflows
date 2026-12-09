from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from codebench_pipeline.category_rules import Text
from codebench_pipeline.models import Digest
from codebench_pipeline.typed_config import ConfigArtifact

RuntimeVersion = Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]
HintFamily = Annotated[str, Field(pattern=r"^CAT-[1-9][0-9]*\.[1-9][0-9]*$")]


class HintRule(ConfigArtifact):
    id: Text
    family: HintFamily
    when: Annotated[str, Field(min_length=1, max_length=8192)]


class InvocationOptions(ConfigArtifact):
    switches: list[Text] = Field(default_factory=list)
    values: list[Text] = Field(default_factory=list)


class HintArguments(InvocationOptions):
    lists: list[Text] = Field(default_factory=list, exclude_if=lambda options: not options)
    booleans: list[Text] = Field(default_factory=list)
    global_options: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    operand_prefix: Text | None = Field(default=None, exclude_if=lambda value: value is None)


class LabelingPrefilter(ConfigArtifact):
    version: Literal[1] = 1
    options: dict[str, InvocationOptions] = Field(default_factory=dict)
    arguments: dict[str, HintArguments] = Field(default_factory=dict, exclude_if=lambda arguments: not arguments)
    help: dict[str, list[Text]] = Field(default_factory=dict, exclude_if=lambda help_words: not help_words)
    exact_invocations: list[Text] = Field(default_factory=list, exclude_if=lambda paths: not paths)
    rules: Annotated[list[HintRule], Field(min_length=1, max_length=128)]

    @model_validator(mode="after")
    def unique_rules(self) -> Self:
        if len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("Labeling prefilter rule IDs must be unique")
        return self

    @property
    def digest(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()


class HintRuntime(ConfigArtifact):
    runtime_version: RuntimeVersion


class HintMatch(ConfigArtifact):
    rule_id: Text
    family: HintFamily


class HintResult(ConfigArtifact):
    id: Text
    status: Literal["match", "miss", "unsupported", "parse_error", "input_error"]
    matches: tuple[HintMatch, ...]

    @model_validator(mode="after")
    def consistent_matches(self) -> Self:
        if bool(self.matches) != (self.status == "match"):
            raise ValueError("Only a matching command can contain matched rules")
        if len({match.rule_id for match in self.matches}) != len(self.matches):
            raise ValueError("A rule cannot match the same row twice")
        return self


class HintBatch(HintRuntime):
    bundle_sha256: Digest
    results: tuple[HintResult, ...]
