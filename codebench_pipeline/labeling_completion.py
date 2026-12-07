import os
from collections.abc import Callable
from dataclasses import dataclass, field

from codebench_pipeline.batch_labeling_config import BatchLabelingConfig, BatchPromptConfig
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_jury_protocol import JURY_CONTRACT, JuryProvider
from codebench_pipeline.labeling_provider import StrictHTTP, StrictSolo, TypedJury
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.storage import IntegrityError, fingerprint
from scripts.dataset_schema import SECRET_PATTERNS


def labeling_role_binding(config: BatchPromptConfig, registered_model: ModelConfig) -> str | None:
    """Derive the production role identity without loading any credentials."""
    jury, override = config.jury, config.labeler_model
    return _role_binding(
        config,
        registered_model,
        (
            TypedJury(StrictHTTP(jury.model)).binding if jury is not None else None,
            StrictSolo(override).binding if override is not None else None,
        ),
    )


def _role_binding(
    config: BatchPromptConfig, registered_model: ModelConfig, adapters: tuple[str | None, str | None]
) -> str | None:
    jury, override = config.jury, config.labeler_model
    if jury is None and override is None:
        return None
    jury_binding, producer_binding = adapters
    return fingerprint(
        {
            "contract": JURY_CONTRACT if jury is not None else "grounded-label-jury-v1",
            "producer": config.producer(registered_model).model_dump(mode="json"),
            "producer_adapter": producer_binding,
            "jury_settings": jury.model_dump(mode="json") if jury is not None else None,
            "jury_adapter": jury_binding,
            **({"single_agent": True} if isinstance(config, BatchLabelingConfig) and config.single_agent else {}),
        }
    )


@dataclass(frozen=True, slots=True)
class BatchExecution:
    model_api_key: str | None = field(repr=False)
    grounding: GroundingCredentials = field(default_factory=GroundingCredentials)
    jury: JuryProvider | None = None
    solo: StrictSolo | None = None

    @classmethod
    def from_environment(cls, model: ModelConfig, config: BatchLabelingConfig) -> "BatchExecution":
        key_env = config.producer(model).api_key_env
        return cls.bind(
            os.environ.get(key_env) if key_env else None,
            GroundingCredentials.from_environment(config.grounding),
            config,
            credential=os.environ.get,
        )

    @classmethod
    def bind(
        cls,
        key: str | None,
        grounding: GroundingCredentials,
        config: BatchLabelingConfig | None,
        *,
        credential: Callable[[str], str | None] | None = None,
    ) -> "BatchExecution":
        if config is None:
            return cls(key, grounding)
        jury, override = config.jury, config.labeler_model
        jury_env = jury.model.api_key_env if jury is not None else None
        jury_key = credential(jury_env) if jury_env is not None and credential is not None else None
        return cls(
            key,
            grounding,
            jury=TypedJury(StrictHTTP(jury.model, jury_key)) if jury is not None else None,
            solo=StrictSolo(override) if override is not None else None,
        )

    def nonsecret_binding(self, config: BatchLabelingConfig, registered_model: ModelConfig) -> str | None:
        jury, override = config.jury, config.labeler_model
        if (jury is None) != (self.jury is None) or (override is None) != (self.solo is None):
            raise IntegrityError("Configured labeling roles do not match the execution adapters")
        return _role_binding(
            config,
            registered_model,
            (
                self.jury.binding if self.jury is not None else None,
                self.solo.binding if self.solo is not None else None,
            ),
        )

    def contains_secret(self, body: bytes) -> bool:
        text = body.decode(errors="replace")
        key = self.model_api_key
        return (
            self.grounding.contains(text)
            or (key is not None and len(key) >= 8 and key in text)
            or any(pattern.search(text) for pattern in SECRET_PATTERNS)
        )
