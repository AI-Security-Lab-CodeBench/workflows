"""Token reservations and durable accounting for opt-in labeling calls."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.labeling_strict_schema import OBJECT
from codebench_pipeline.repository_receipts import publish_bytes
from codebench_pipeline.storage import IntegrityError


@dataclass(frozen=True)
class CallBudget:
    effort: Literal["medium", "high"]
    thinking: int
    visible: int

    @property
    def total(self) -> int:
        return self.thinking + self.visible

    def configure(self, body: dict[str, JsonValue]) -> None:
        body.pop("chat_template_kwargs", None)
        body.update(
            reasoning_effort=self.effort, thinking_token_budget=self.thinking, max_completion_tokens=self.total,
        )


LIGHT: Final = CallBudget("medium", 1024, 512)
EDIT: Final = CallBudget("medium", 1024, 2048)
PROPOSE: Final = CallBudget("medium", 1536, 2048)
FINALIZE: Final = CallBudget("medium", 1536, 4096)
VERIFY: Final = CallBudget("high", 3072, 2048)
ASSESS: Final = CallBudget("high", 4096, 1536)
ENDORSE: Final = CallBudget("high", 4096, 1024)
ROW_TOKENS: Final = 40_960


class BudgetExhausted(InferenceError):
    """The row cannot reserve a call and its mandatory successors."""


class BudgetViolation(InferenceError):
    """The first generation did not meet its wire budget."""


class RowBudget:
    def __init__(self, path: Path, ancestors: tuple[Path, ...] = ()) -> None:
        self.path = path
        self.spent = self.calls = 0
        for directory in (path, *ancestors):
            for entry in directory.glob("budget-*.reserved"):
                reservation = int(entry.read_text())
                actual = entry.with_suffix(".used")
                charge = int(actual.read_text()) if actual.exists() else reservation
                if reservation <= 0 or charge < 0:
                    raise IntegrityError("Invalid persisted labeling token charge")
                self.spent += charge
                if directory == path:
                    self.calls += 1

    def fits(self, profile: CallBudget, *, remaining: int = 0) -> bool:
        return self.spent + profile.total + remaining <= ROW_TOKENS

    def generate(self, profile: CallBudget, remaining: int, invoke: Callable[[], bytes]) -> bytes:
        if not self.fits(profile, remaining=remaining):
            raise BudgetExhausted("Row generation budget cannot reserve mandatory calls")
        entry = self.path / f"budget-{self.calls:03d}.reserved"
        publish_bytes(entry, str(profile.total).encode())
        self.calls += 1
        self.spent += profile.total
        raw = invoke()
        try:
            usage = OBJECT.validate_json(raw).get("usage")
        except ValueError as error:
            raise BudgetViolation("Invalid generation envelope") from error
        generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        thinking = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if type(generated) is int and generated >= 0:
            self.spent += generated - profile.total
            publish_bytes(entry.with_suffix(".used"), str(generated).encode())
        if (
            type(thinking) is not int or type(generated) is not int
            or not 0 <= thinking <= min(generated, profile.thinking)
            or not 0 <= generated - thinking <= profile.visible
        ):
            raise BudgetViolation("Generation did not prove its separate thinking and visible token caps")
        return raw
