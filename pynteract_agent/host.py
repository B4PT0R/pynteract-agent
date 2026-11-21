"""Opt-in, in-process driver for one externally submitted async operation at a time."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from itertools import count
from typing import Any, Generic, Literal, TypeVar

from pynteract import Shell, ShellResponse

from .agent import Py

T = TypeVar("T")
OperationKind = Literal["cell", "ask", "call"]
OperationStatus = Literal["pending", "running", "cancelling", "completed", "failed", "cancelled"]


class Operation(Generic[T]):
    """Track one operation without exposing its task to observers."""

    def __init__(
        self, id: int, kind: OperationKind, run: Callable[[], Awaitable[T]],
    ) -> None:
        self.id = id
        self.kind = kind
        self._started = False
        self._cancel_requested = False
        loop = asyncio.get_running_loop()
        ready = loop.create_future()
        self._task = loop.create_task(self._run(ready, run), name=f"py-host:{kind}:{id}")
        self._task.add_done_callback(self._observe_failure)
        # If the host uses an eager task factory, let submit return the handle
        # before the first cell hook or agent event can run.
        ready.set_result(None)

    async def _run(self, ready: asyncio.Future[None], run: Callable[[], Awaitable[T]]) -> T:
        await ready
        self._started = True
        return await run()

    @staticmethod
    def _observe_failure(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            task.exception()  # A submitter may only poll status and never wait.

    @property
    def done(self) -> bool:
        return self._task.done()

    @property
    def status(self) -> OperationStatus:
        task = self._task
        if task.cancelled():
            return "cancelled"
        if task.done():
            if task.exception() is not None:
                return "failed"
            result = task.result()
            if self.kind == "cell" and isinstance(result, ShellResponse) and result.exception is not None:
                return "failed"
            return "completed"
        if self._cancel_requested:
            return "cancelling"
        return "running" if self._started else "pending"

    def _check_loop(self) -> None:
        if asyncio.get_running_loop() is not self._task.get_loop():
            raise RuntimeError("Operation must be controlled on its host event loop")

    def cancel(self) -> bool:
        """Request cooperative cancellation. True does not mean work has stopped."""
        self._check_loop()
        if self.done or self._cancel_requested:
            return False
        self._cancel_requested = self._task.cancel()
        return self._cancel_requested

    async def wait(self) -> T:
        """Get the native result; cancelling this wait does not cancel the work."""
        self._check_loop()
        return await asyncio.shield(self._task)


class LocalHost:
    """Drive a borrowed Py attachment and its Shell from one event loop, with no queue."""

    def __init__(self, agent: Py) -> None:
        self.agent = agent
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sequence = count(1)
        self._operation: Operation[Any] | None = None

    @property
    def shell(self) -> Shell:
        return self.agent.shell

    @property
    def active(self) -> Operation[Any] | None:
        operation = self._operation
        return operation if operation is not None and not operation.done else None

    def _submit(self, kind: OperationKind, run: Callable[[], Awaitable[T]]) -> Operation[T]:
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            raise RuntimeError("LocalHost submissions must use the same event loop")
        if self.agent.closed or self.shell.closed:
            raise RuntimeError("Cannot submit to a closed agent or Shell")
        if self.active is not None:
            raise RuntimeError("LocalHost is already running an operation")
        if getattr(self.shell, "active_run_context", None) is not None:
            raise RuntimeError("Submit from the host, not from inside a Shell cell")
        self._loop = loop
        operation = Operation(next(self._sequence), kind, run)
        self._operation = operation
        operation._task.add_done_callback(self._release)
        return operation

    def _release(self, task: asyncio.Task[Any]) -> None:
        # A new operation may already have been submitted since task finished.
        if self._operation is not None and self._operation._task is task:
            self._operation = None

    def submit_cell(self, code: str, *, filename: str | None = None) -> Operation[ShellResponse]:
        """Run a cell via Shell.arun; Python errors are kept in its response."""
        return self._submit("cell", lambda: self.shell.arun(code, filename=filename))

    def submit_ask(self, prompt: str) -> Operation[str]:
        """Run a root conversational turn and return its text."""
        return self._submit("ask", lambda: self.agent.aask(prompt))

    def submit_call(self, prompt: str, **params: Any) -> Operation[Any]:
        """Run a root programmatic turn and return its native Python object."""
        return self._submit("call", lambda: self.agent.acall(prompt, **params))
