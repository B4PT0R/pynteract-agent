from __future__ import annotations

from modict import modict
from the_framework.agent.models.responses import Message
from pynteract import ShellResponse

from .utils import truncate_middle


class BaseModel(modict):
    """JSON-shaped application data."""

    _config = modict.config(enforce_json=True)


class ShellObservation(BaseModel):
    code: str = modict.field(required="always")
    output: str = modict.field(required="always")

    @classmethod
    def from_response(
        cls,
        response: ShellResponse,
        output_limit: int,
    ) -> ShellObservation:
        output = (response.stdout or "") + (response.stderr or "")
        output = truncate_middle(output, output_limit)
        return cls(code=response.input or "", output=output or "(no output)")

    def as_message(self) -> Message:
        return Message.from_text(
            role="user",
            text=(
                "The user executed this cell in the shared Python session:\n\n"
                f"```python\n{self.code}\n```\n\n"
                f"Observed output:\n```text\n{self.output.rstrip()}\n```"
            ),
        )


class Config(BaseModel):
    """Limits and observation policy for the Py attachment."""

    _config = modict.config(enforce_json=True, extra="forbid")

    max_tool_rounds: int = 32
    max_turn_depth: int = 8
    max_cell_output: int = 40_000
    include_shell_history: bool = True
    observe_shell_cells: bool = True

    def check_limits(self) -> None:
        for name in ("max_tool_rounds", "max_turn_depth", "max_cell_output"):
            value = self[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
