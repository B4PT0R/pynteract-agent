"""Conversation state, native call references, and direct reentrant turns."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

from pynteract import Cell
from the_framework.agent import Agent as FrameworkAgent, Session

from .models import Config

_UNSET = object()


def execution_owner():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), task


@dataclass
class Turn:
    session: Session
    owner: tuple
    parent: Turn | None
    asynchronous: bool
    prompt: str | None = None
    params: dict[str, Any] | None = None
    result: Any = _UNSET
    exit_error: Exception | None = None
    tool_cell: Cell | None = None
    active: bool = True
    summary: str | None = None
    tool_runner: Callable | None = None
    namespace: dict[str, Any] | None = None
    chunks: list[str] = field(default_factory=list)
    final_text: str = ""
    generation_event: object | None = None

    @property
    def depth(self):
        return self.parent.depth + 1 if self.parent else 1

    def execution_context(self, depth_limit):
        return {
            "session_id": self.session.id,
            "mode": "asynchronous" if self.asynchronous else "synchronous",
            "depth": self.depth,
            "max_turn_depth": depth_limit,
            "active_task": self.prompt,
            "programmatic": self.params is not None,
            "scoped": self.namespace is not None,
            "call_param_names": list(self.params) if self.params is not None else [],
        }


class Conversation:
    def __init__(self, agent: FrameworkAgent, config: Config):
        self.agent = agent
        self.config = config
        self.current: ContextVar[Turn | None] = ContextVar("py_turn", default=None)
        self._relay: ContextVar[tuple[Turn, tuple] | None] = ContextVar("py_relay", default=None)
        self._lock = threading.Lock()
        self.closed = False

    @contextmanager
    def exclusive(self, *, allow_closed=False):
        if self.closed and not allow_closed:
            raise RuntimeError("This agent is closed")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Py is already executing; concurrent operations on a shared session are not supported")
        try:
            if self.closed and not allow_closed:
                raise RuntimeError("This agent is closed")
            yield
        finally:
            self._lock.release()

    def _owns(self, turn):
        owner = execution_owner()
        relay = self._relay.get()
        return turn.owner == owner or (
            relay is not None and relay[0] is turn and relay[1] == owner
        )

    def owned_turn(self):
        turn = self.current.get()
        if turn is None or not turn.active or not self._owns(turn):
            raise RuntimeError("This operation requires an active agent turn in this task")
        return turn

    @contextmanager
    def relay(self, turn):
        """Select a branch while its parent executes one tool on its behalf."""
        parent = self.owned_turn()
        if turn.parent is not parent or not turn.active:
            raise RuntimeError("Cannot execute a tool for an inactive or unrelated branch")
        token = self.current.set(turn)
        relay = self._relay.set((turn, execution_owner()))
        try:
            yield
        finally:
            self._relay.reset(relay)
            self.current.reset(token)

    @contextmanager
    def turn(self, asynchronous, prompt=None, params=None, *, fork_session=None,
             tool_runner=None, fork_globals=None):
        parent = self.current.get()
        owner = execution_owner()
        forked = fork_session is not None
        if forked and parent is None:
            raise RuntimeError("Cannot fork without a parent turn")
        if parent is not None:
            if not parent.active:
                raise RuntimeError("The parent agent turn has already finished")
            if not forked and not self._owns(parent):
                raise RuntimeError("Nested agent calls must be awaited directly in the current task, not delegated to another task")
            if parent.asynchronous != asynchronous:
                raise RuntimeError("Nested agent calls must use the enclosing turn's sync/async API")
        limit = self.config.max_turn_depth
        if limit < 1:
            raise ValueError("max_turn_depth must be positive")
        if parent and parent.depth >= limit:
            raise RuntimeError(f"Agent exceeded {limit} nested turns")
        with nullcontext() if parent else self.exclusive():
            namespace = None
            if params is not None or parent is not None:
                # Forks run in another task, but inherit the joining call site.
                enclosing = fork_globals if forked else self.shell.active_globals
                if enclosing is None and parent is not None:
                    enclosing = parent.namespace
                namespace = self.shell.call_namespace(enclosing)
            scope = (self.agent.subturn(from_session=fork_session) if parent else
                     nullcontext(self.agent.session))
            status = "completed"
            turn = None
            try:
                with scope as session:
                    turn = Turn(
                        session=session, owner=owner, parent=parent, asynchronous=asynchronous,
                        prompt=prompt, params=params, tool_runner=tool_runner, namespace=namespace,
                    )
                    token = self.current.set(turn)
                    try:
                        yield turn
                    finally:
                        turn.active = False
                        self.current.reset(token)
            except BaseException:
                status = "interrupted or failed"
                raise
            finally:
                if parent and not forked and turn is not None:
                    self.record_child_outcome(turn, status)

    def record_child_outcome(self, turn, status="completed"):
        outcome = {"session_id": turn.session.id, "depth": turn.depth, "status": status}
        if status == "completed" and turn.summary is not None:
            outcome["summary"] = turn.summary
        self.agent.add_message(
            "developer", "Nested turn outcome:\n" + json.dumps(outcome, ensure_ascii=False),
        )

    def active_call(self):
        turn = self.current.get()
        if turn is None or not turn.active or turn.params is None:
            raise RuntimeError("No programmatic agent call is active")
        if not self._owns(turn):
            raise RuntimeError("Call parameters and results belong to the executing task/thread")
        return turn
