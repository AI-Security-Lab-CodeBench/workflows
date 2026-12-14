from pathlib import Path
from typing import Annotated, Final, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, JsonValue, field_validator, model_validator

from codebench_pipeline.command_similarity import DEFAULT_COMMAND_SIMILARITY, CommandSimilarity
from codebench_pipeline.grounding_tools import LiveGroundingConfig
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_contracts import Category
from codebench_pipeline.rules_snippets import Snippet, SnippetInfo, SnippetLibrary
from codebench_pipeline.storage import IntegrityError, fingerprint, open_directory, open_regular_file
from codebench_pipeline.typed_config import ConfigArtifact

_DEFAULT_CONFIGURATION: Final = Path(__file__).resolve().parents[1] / "business-configs" / "bashguard"
_MAX_CONFIG_BYTES: Final = 1024 * 1024


class SplitPin(ConfigArtifact):
    digest: Digest
    row_count: int = Field(gt=0)


class RulesRuntime(ConfigArtifact):
    base_url: str
    version: Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]

    @field_validator("base_url")
    @classmethod
    def require_endpoint(cls, value: str) -> str:
        endpoint = urlsplit(value)
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.path not in {"", "/"}
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Expected a Bashguard HTTP origin without credentials")
        return value


class GuidePin(ConfigArtifact):
    path: Literal["guide.json"]
    sha256: Digest


class SampleCount(ConfigArtifact):
    count: int = Field(gt=0)


class SamplePercent(ConfigArtifact):
    percent: float = Field(gt=0, le=100)


type SampleSelection = SampleCount | SamplePercent
DEFAULT_SAMPLE: Final = SampleCount(count=200)


class PatternBatching(ConfigArtifact):
    rows_per_batch: int = Field(default=16, ge=1)
    parallel_batches: int = Field(default=32, ge=1, le=32)
    command_similarity: CommandSimilarity = Field(
        default=DEFAULT_COMMAND_SIMILARITY, exclude_if=lambda value: value == DEFAULT_COMMAND_SIMILARITY
    )


DEFAULT_PATTERN_BATCHING: Final = PatternBatching()


type NonDenyControls = Annotated[tuple[Annotated[str, Field(min_length=1, max_length=4096)], ...], Field(max_length=256)]


def non_deny_controls_digest(commands: tuple[str, ...]) -> Digest | None:
    return fingerprint(list(commands)) if commands else None


class RulesPolicy(ConfigArtifact):
    runtime: RulesRuntime
    prompt_guide: GuidePin
    snippet_library_sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    categories: tuple[Category, ...] = Field(min_length=1)
    grader_model: str | None = Field(default=None, pattern=r"\S", exclude_if=lambda v: v is None,
        description="Optional independent model on the registered endpoint. Defaults to the construction model.")
    sample: SampleSelection = DEFAULT_SAMPLE
    non_deny_controls: NonDenyControls = Field(default=(), exclude_if=lambda value: not value,
        description="Synthetic commands on which a deny rule must not fire. Used only during finalization.")

    pattern_documentation: LiveGroundingConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    pattern_batching: PatternBatching = Field(default=DEFAULT_PATTERN_BATCHING,
                                               exclude_if=lambda value: value == DEFAULT_PATTERN_BATCHING)
    pattern_temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False,
                                       exclude_if=lambda value: value == 0)

    @model_validator(mode="after")
    def require_distinct_categories(self) -> Self:
        if len(set(self.categories)) != len(self.categories):
            raise IntegrityError("Rules registration requires distinct categories")
        return self


class PromptGuide(ConfigArtifact):
    instructions: str = Field(min_length=1)
    examples: tuple[dict[str, JsonValue], ...] = Field(min_length=1)


class RegisteredRules(ConfigArtifact):
    registration: RulesPolicy
    digest: Digest
    guide: str
    snippet_library: SnippetLibrary | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def verify_guide(self) -> Self:
        guide = self.guide.encode()
        if len(guide) > _MAX_CONFIG_BYTES or sha256(guide) != self.registration.prompt_guide.sha256:
            raise IntegrityError("Rules guide differs from the registered checksum")
        PromptGuide.model_validate_json(guide)
        if self.registration.snippet_library_sha256 != (self.snippet_library.digest if self.snippet_library else None):
            raise IntegrityError("Snippet library differs from the registered checksum")
        return self

    @classmethod
    def approve(cls, payload: bytes, expected_sha256: str, guide: str, *, saved_library: SnippetLibrary | None = None) -> Self:
        if len(payload) > _MAX_CONFIG_BYTES or sha256(payload) != expected_sha256:
            raise IntegrityError("Rules registration digest mismatch")
        registration = RulesPolicy.model_validate_json(payload)
        if registration.snippet_library_sha256 and saved_library is None:
            saved_library = read_snippet_library()
        return cls(registration=registration, digest=expected_sha256, guide=guide, snippet_library=saved_library)


class HistoricalRulesPolicy(RulesPolicy):
    train: SplitPin | None = None
    test: SplitPin | None = None


class HistoricalRegisteredRules(ConfigArtifact):
    registration: HistoricalRulesPolicy
    digest: Digest
    guide: str
    snippet_library: SnippetLibrary | None = Field(default=None, exclude_if=lambda value: value is None)


class _SnippetIndex(ConfigArtifact):
    snippets: tuple[SnippetInfo, ...] = Field(min_length=1, max_length=128)


def read_snippet_library() -> SnippetLibrary:
    directory = _DEFAULT_CONFIGURATION / "snippets"
    with open_directory(directory) as handle:
        with open_regular_file(handle, "index.json") as stream:
            payload = stream.read(65537)
        if len(payload) > 65536:
            raise IntegrityError("Snippet index exceeds 65536 bytes")
        index = _SnippetIndex.model_validate_json(payload)
        snippets: list[Snippet] = []
        for item in index.snippets:
            with open_regular_file(handle, item.id + ".cel") as stream:
                source = stream.read(4097)
            if len(source) > 4096:
                raise IntegrityError("Snippet source exceeds 4096 bytes")
            snippets.append(Snippet(**item.model_dump(), cel=source.decode().strip()))
    return SnippetLibrary(snippets=tuple(snippets))


def read_rules_guide() -> str:
    with open_directory(_DEFAULT_CONFIGURATION) as handle, open_regular_file(handle, "guide.json") as stream:
        content = stream.read(_MAX_CONFIG_BYTES + 1)
    if len(content) > _MAX_CONFIG_BYTES:
        raise IntegrityError("Rules guide exceeds the registration size limit")
    return content.decode("utf-8")
