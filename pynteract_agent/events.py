from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from modict import modict

from .models import BaseModel


class Event(BaseModel):
    """Application activity correlated with its conversation and nested turn."""

    type: str = modict.field(required="always")
    session_id: str | None = None
    parent_session_id: str | None = None
    depth: int = 0


class TurnStarted(Event):
    type: str = "turn.started"
    session_id: str = modict.field(required="always")
    history_size: int = modict.field(required="always")
    parent_session_id: str | None = None
    depth: int = 1


class TextDelta(Event):
    type: str = "text.delta"
    text: str = modict.field(required="always")


class ToolStarted(Event):
    type: str = "tool.started"
    name: str = modict.field(required="always")
    call_id: str = modict.field(required="always")
    input: str = modict.field(required="always")


class ToolCompleted(Event):
    type: str = "tool.completed"
    name: str = modict.field(required="always")
    call_id: str = modict.field(required="always")
    output: str = modict.field(required="always")


class ShellCellCompleted(Event):
    type: str = "shell.cell.completed"
    cell_name: str | None = None
    origin: str | None = None
    code: str = modict.field(required="always")
    output: str = modict.field(required="always")


class TurnCompleted(Event):
    type: str = "turn.completed"
    text: str = modict.field(required="always")
    session_id: str | None = None


class TurnFailed(Event):
    type: str = "turn.failed"
    error: str = modict.field(required="always")
    session_id: str | None = None


class ContextUsageUpdated(Event):
    type: str = "context.usage.updated"
    context_tokens: int | None = None
    token_limit: int = modict.field(required="always")


EventHandler = Callable[[Event], Any]


class EventBus:
    """Own the application's event handlers and dispatch contract."""

    def __init__(self) -> None:
        self._handlers = modict()

    def on(self, event_type: str, handler: EventHandler) -> None:
        handlers = self._handlers.setdefault(event_type, [])
        if handler not in handlers:
            handlers.append(handler)

    def off(self, event_type: str, handler: EventHandler) -> None:
        handlers = self._handlers.get(event_type, [])
        if handler in handlers:
            handlers.remove(handler)

    def emit(self, event: Event) -> Event:
        if not isinstance(event, Event):
            raise TypeError(f"Expected an application Event, got {event!r}")
        for handler in self._matching_handlers(event):
            result = handler(event)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError(
                    "Asynchronous event handlers require `await events.aemit(...)`"
                )
        return event

    async def aemit(self, event: Event) -> Event:
        """Dispatch handlers in registration order, awaiting when necessary."""

        if not isinstance(event, Event):
            raise TypeError(f"Expected an application Event, got {event!r}")
        for handler in self._matching_handlers(event):
            result = handler(event)
            if inspect.isawaitable(result):
                await result
        return event

    def _matching_handlers(self, event: Event) -> tuple[EventHandler, ...]:
        return (
            *tuple(self._handlers.get(event.type, [])),
            *tuple(self._handlers.get("*", [])),
        )

    @contextmanager
    def temporary_handler(
        self,
        event_type: str,
        handler: EventHandler,
    ) -> Iterator[None]:
        if handler in self._handlers.get(event_type, ()):
            yield
            return
        self.on(event_type, handler)
        try:
            yield
        finally:
            self.off(event_type, handler)

    @contextmanager
    def buffer(self, event_type: str = "*", *, max_events: int = 256) -> Iterator[deque[Event]]:
        """Collect recent events without running presentation code in the turn.

        The host drains the deque on the owning thread. Overflow drops the
        oldest event; this is a presentation buffer, not an audit log.
        """
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events <= 0:
            raise ValueError("max_events must be a positive integer")
        pending: deque[Event] = deque(maxlen=max_events)
        with self.temporary_handler(event_type, pending.append):
            yield pending
