"""Structured async delegation with tool execution on the joining task."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from collections.abc import Awaitable, Callable
from typing import Any

from .conversation import Turn


@dataclass(frozen=True, slots=True)
class CallRequest:
    """An unstarted programmatic call; argument values remain Python references."""

    prompt: str
    params: dict[str, Any]


@dataclass(slots=True)
class _ToolRequest:
    turn: Turn
    execute: Callable[[], Awaitable[Any]]
    reply: asyncio.Future


class _BranchCancelled(Exception):
    """Make TaskGroup interrupt the relay when a model branch cancels itself."""


class Batch:
    """Own the worker lifetime and relay their tool requests to the joining task."""

    def __init__(self, conversation):
        self.conversation = conversation
        self.queue: asyncio.Queue[_ToolRequest | None] = asyncio.Queue()

    async def resolve(self, turn, execute):
        reply = asyncio.get_running_loop().create_future()
        self.queue.put_nowait(_ToolRequest(turn, execute, reply))
        return await reply

    async def _serve(self, request):
        if request.reply.done():
            return
        try:
            with self.conversation.relay(request.turn):
                result = await request.execute()
        except Exception as error:
            if not request.reply.done():
                request.reply.set_exception(error)
        else:
            if not request.reply.done():
                request.reply.set_result(result)

    async def _join(self, tasks):
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if any(task.cancelled() for task in done):
                raise _BranchCancelled
        self.queue.put_nowait(None)

    async def run(self, requests, run_branch):
        branch_cancelled = False
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(run_branch(request)) for request in requests]
                group.create_task(self._join(tasks))
                while (request := await self.queue.get()) is not None:
                    await self._serve(request)
        except* _BranchCancelled:
            branch_cancelled = True
        if branch_cancelled:
            raise asyncio.CancelledError("A Py.gather branch was cancelled")
        return [task.result() for task in tasks]
