"""Opt-in terminal presentation of Py's application events."""
from __future__ import annotations

import sys
from typing import TextIO

from .events import Event


class TerminalRenderer:
    """Render text and failures to host streams, outside cell capture.

    Construct before entering a cell: the streams are bound once rather than
    looking up Pynteract's temporary stdout/stderr proxies on each event.
    Python output continues through the Shell's own hooks.
    """

    def __init__(
        self, *, output: TextIO | None = None, errors: TextIO | None = None,
    ) -> None:
        self.output = sys.stdout if output is None else output
        self.errors = sys.stderr if errors is None else errors
        self._line_open = False

    def __call__(self, event: Event) -> None:
        if event.type == "text.delta" and event.text:
            self.output.write(event.text)
            self.output.flush()
            self._line_open = not event.text.endswith("\n")
        elif event.type in {"tool.started", "turn.completed", "turn.failed"}:
            self.finish()
            if event.type == "turn.failed":
                self.errors.write(event.error + "\n")
                self.errors.flush()

    def finish(self) -> None:
        """Finish an unterminated line, including on terminal interruption."""
        if self._line_open:
            self.output.write("\n")
            self.output.flush()
            self._line_open = False
