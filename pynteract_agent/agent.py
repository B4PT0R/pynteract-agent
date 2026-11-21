from __future__ import annotations

import asyncio
import math
from collections.abc import Coroutine
from functools import partial
from typing import Any, Never, Self

from pynteract import CellExit, Shell
from the_framework.agent import Agent as FrameworkAgent
from the_framework.agent import AgentBackend, AgentSpec, CompactionResponse, CustomTool, Session
from the_framework.agent.models.responses import Message, ResponseItem

from . import _runtime
from ._gather import Batch, CallRequest
from .conversation import Conversation, _UNSET
from .events import (
    ContextUsageUpdated, EventBus, TextDelta, ToolCompleted, ToolStarted,
    TurnCompleted, TurnFailed, TurnStarted,
)
from .installation import Attachment
from .models import Config
from .utils import root_join, text_content, truncate_middle


_MAX_TURN_SUMMARY = 1200


class Py:
    """Attach a Framework Agent to one ordinary, persistent Pynteract Shell.

    Methods select native blocking or asynchronous I/O from the execution context.
    Clients are lazy and may be injected
    independently; borrowed clients and shells are never closed by Py.
    """

    def __init__(self, session: Session | None = None, *, client: Any = None,
                 async_client: Any = None, shell: Shell | None = None,
                 spec: AgentSpec | None = None, **config: Any) -> None:
        if shell is not None:
            Attachment.check_available(shell)
        self.config = Config(**config)
        self.config.check_limits()
        self.spec = spec if spec is not None else AgentSpec(name="py", configuration={
            "model": "gpt-6.2-sol",
            "reasoning": {"effort": "medium"},
            "compaction": {"context_token_limit": 256_000},
        })
        self._backend = AgentBackend(client=client, async_client=async_client, sync_fallback=False)
        self.events = EventBus()
        self._conversation = Conversation(self._build_agent(session), self.config)
        self._attachment = Attachment(self, shell)
        self._conversation.shell = self.shell

    @property
    def agent(self) -> FrameworkAgent:
        """The one Framework agent attached to this Shell."""
        return self._conversation.agent

    @property
    def session(self) -> Session:
        return self.agent.session

    @property
    def shell(self) -> Shell:
        return self._attachment.shell

    @property
    def closed(self) -> bool:
        return self._conversation.closed

    @property
    def client(self):
        """The Framework backend's lazy blocking client."""
        return self._backend.client

    @property
    def async_client(self):
        """The Framework backend's lazy asynchronous client."""
        return self._backend.async_client

    def _emit(self, event, asynchronous):
        turn = self._conversation.current.get()
        event.session_id = self.session.id
        event.depth = turn.depth if turn else 0
        event.parent_session_id = turn.parent.session.id if turn and turn.parent else None
        return partial(self.events.aemit if asynchronous else self.events.emit, event)

    def add_history_item(self, item):
        return self.agent.add_response_item(ResponseItem.from_dict(item))

    def add_message(self, role, text=None, content=None):
        return self.agent.add_message(role, text, content)

    def notify(self, text):
        """Append a developer observation to the model's next context."""
        if self.closed:
            raise RuntimeError("This agent is closed")
        return self.add_message("developer", text)

    @property
    def call_params(self) -> dict[str, Any]:
        """The current call's input objects, by reference rather than JSON copies."""
        return self._conversation.active_call().params

    def end_turn(self, result: Any = None, *, summary: str | None = None) -> Never:
        """Return a native result and optionally summarize it for the calling turn."""
        turn = self._conversation.active_call()
        if turn.tool_cell is None:
            raise RuntimeError("py.end_turn requires a running Python tool cell")
        if summary is not None:
            if not isinstance(summary, str):
                raise TypeError("py.end_turn summary must be a string or None")
            summary = truncate_middle(summary.strip(), _MAX_TURN_SUMMARY) or None
        turn.summary = summary
        raise CellExit(turn.tool_cell, result)

    def run_python_code(self, code: str) -> str | Coroutine[Any, Any, str]:
        return self._dispatch(self._attachment.execute, code)

    async def arun_python_code(self, code: str) -> str:
        return await _runtime.arun(self._attachment.execute(True, code))

    def _build_agent(self, session=None):
        agent = self.spec.build_agent(session, backend=self._backend)
        agent.configs.parallel_tool_calls = False
        agent.add_instruction(text_content(root_join("prompts", "system.md")), name="pynteract")
        agent.add_tool(CustomTool.from_function(
            self.run_python_code, async_func=self.arun_python_code,
            name="run_python_code",
            description="Execute Python in the shared Pynteract Shell and return its captured output.",
        ))
        agent.add_provider(self.execution_context, channels=("text",))
        for hook in (self.on_event, self.before_tool_call, self.after_tool_call,
                     self.execute_tool, self.after_generation):
            agent.add_hook(hook)
        return agent

    def execution_context(self):
        """Current Shell mode, call arguments and scope; never saved in history."""
        turn = self._conversation.current.get()
        if turn is not None:
            return turn.execution_context(self.config.max_turn_depth)

    def _publish(self, asynchronous, event):
        yield self._emit(event, asynchronous)

    def on_event(self, event):
        turn = self._conversation.current.get()
        if turn is None:
            return
        if event.type == "agent.response_item.added":
            item = event.item
            if isinstance(item, Message) and item.role == "assistant":
                turn.final_text = "".join(part.text for part in item.content if part.type == "output_text")
        elif event.type == "agent.text.delta" and event.channel == "output":
            turn.chunks.append(event.delta)
            return self._dispatch(self._publish, TextDelta(text=event.delta))

    def before_tool_call(self, event):
        call = event.tool_call
        if self._conversation.current.get() is not None and call.type == "custom_tool_call":
            return self._dispatch(self._publish, ToolStarted(name=call.name, call_id=call.call_id, input=call.input))

    def after_tool_call(self, event):
        if self._conversation.current.get() is None:
            return
        call = event.tool_call
        if call.type == "custom_tool_call":
            return self._dispatch(self._publish, ToolCompleted(name=call.name, call_id=call.call_id, output=event.output.output))

    async def execute_tool(self, execute):
        turn = self._conversation.current.get()
        if turn is not None and turn.tool_runner is not None:
            return await turn.tool_runner(turn, execute)
        return await execute()

    def _generation_ended(self, event):
        turn = self._conversation.current.get()
        if turn is not None:
            turn.generation_event = event

    def after_generation(self, _):
        turn = self._conversation.current.get()
        event = turn.generation_event if turn is not None else None
        if event is not None and event.status == "completed":
            usage = event.usage
            counts = (usage.get("input_tokens"), usage.get("output_tokens")) if usage is not None else ()
            return self._dispatch(self._publish, ContextUsageUpdated(
                context_tokens=sum(counts) if counts and all(n is not None for n in counts) else None,
                token_limit=self.agent.configs.compaction.context_token_limit,
            ))

    def _generate(self, asynchronous):
        turn = self._conversation.current.get()
        events = self.agent.events
        events.subscribe("agent.generation.end", self._generation_ended)
        try:
            yield self._emit(TurnStarted(session_id=self.session.id, history_size=len(self.session.history)), asynchronous)
            agent = self.agent
            yield partial(agent.arun if asynchronous else agent.run, turn.prompt,
                          max_steps=self.config.max_tool_rounds,
                          require_completed_response=True)
            if turn.exit_error is not None:
                raise turn.exit_error
            if turn.params is not None and turn.result is _UNSET:
                raise RuntimeError("Agent finished without calling py.end_turn()")
            reply = "".join(turn.chunks) or turn.final_text
            yield self._emit(TurnCompleted(text=reply), asynchronous)
            return reply
        except BaseException as exc:
            self.session.sanitize()
            yield self._emit(TurnFailed(error=f"{type(exc).__name__}: {exc}"), asynchronous)
            raise
        finally:
            events.unsubscribe("agent.generation.end", self._generation_ended)

    def _turn(self, asynchronous, prompt=None, params=None):
        self.config.check_limits()
        with self._conversation.turn(asynchronous, prompt, params) as turn:
            text = yield from self._generate(asynchronous)
            return text if params is None else turn.result

    def ask(self, prompt: str) -> str | Coroutine[Any, Any, str]:
        """Return conversational text; await the call in asynchronous code."""
        return self._dispatch(self._turn, prompt)

    async def aask(self, prompt: str) -> str:
        return await _runtime.arun(self._turn(True, prompt))

    def call(self, prompt: str, **params: Any) -> Any:
        """Return a selected object; await the call in asynchronous code."""
        return self._dispatch(self._turn, prompt, params)

    __call__ = call

    async def acall(self, prompt: str, **params: Any) -> Any:
        return await _runtime.arun(self._turn(True, prompt, params))

    def request(self, prompt: str, **params: Any) -> CallRequest:
        """Describe a programmatic call without starting it, for ``gather``."""
        return CallRequest(prompt, params)

    async def gather(self, *requests: CallRequest, timeout: float | None = None) -> tuple[Any, ...]:
        """Run independent model turns with serialized tools and an optional deadline in seconds."""
        parent = self._conversation.owned_turn()
        if not parent.asynchronous:
            raise RuntimeError("Py.gather requires an asynchronous agent turn")
        if not all(isinstance(request, CallRequest) for request in requests):
            raise TypeError("Py.gather expects unstarted requests from py.request(...)")
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Py.gather timeout must be finite and positive")
        if not requests:
            return ()
        self.config.check_limits()
        if parent.depth >= self.config.max_turn_depth:
            raise RuntimeError(f"Agent exceeded {self.config.max_turn_depth} nested turns")
        snapshot = parent.session.fork_context()
        batch = Batch(self._conversation)
        fork_globals = self.shell.active_globals

        async def run_branch(request):
            with self._conversation.turn(
                True, request.prompt, dict(request.params),
                fork_session=snapshot, tool_runner=batch.resolve, fork_globals=fork_globals,
            ) as turn:
                await _runtime.arun(self._generate(True))
            return turn

        async with asyncio.timeout(timeout):
            turns = await batch.run(requests, run_branch)
        for turn in turns:
            self._conversation.record_child_outcome(turn)
        return tuple(turn.result for turn in turns)

    def generate(self) -> str | Coroutine[Any, Any, str]:
        return self._dispatch(self._turn)

    async def agenerate(self) -> str:
        return await _runtime.arun(self._turn(True))

    def _manual_compact(self, asynchronous):
        self.config.check_limits()
        with self._conversation.exclusive():
            agent = self.agent
            return (yield agent.acompact if asynchronous else agent.compact)

    def compact(self) -> CompactionResponse | Coroutine[Any, Any, CompactionResponse]:
        return self._dispatch(self._manual_compact)

    async def acompact(self) -> CompactionResponse:
        return await _runtime.arun(self._manual_compact(True))

    def _interact(self, asynchronous):
        if self.closed:
            raise RuntimeError("This agent is closed")
        from .terminal import TerminalRenderer
        renderer = TerminalRenderer()
        with self.events.temporary_handler("*", renderer):
            try:
                return (yield self.shell.ainteract if asynchronous else self.shell.interact)
            finally:
                renderer.finish()

    def interact(self) -> int | Coroutine[Any, Any, int]:
        return self._dispatch(self._interact)

    async def ainteract(self) -> int:
        return await _runtime.arun(self._interact(True))

    def _close(self, asynchronous):
        with self._conversation.exclusive(allow_closed=True):
            if not asynchronous:
                self._backend.check_blocking_close()
            if not self.closed:
                self._attachment.detach()
                self._conversation.closed = True
            yield self._backend.aclose if asynchronous else self._backend.close

    def close(self) -> None | Coroutine[Any, Any, None]:
        """Detach and close owned resources; await in asynchronous code."""
        return self._dispatch(self._close)

    def _dispatch(self, workflow, *args):
        turn = self._conversation.current.get()
        if turn is not None:
            asynchronous = turn.asynchronous
        else:
            cell = getattr(self.shell, "active_run_context", None)
            asynchronous = cell.asynchronous if cell is not None else _runtime.in_async_context()
        operations = workflow(asynchronous, *args)
        return _runtime.arun(operations) if asynchronous else _runtime.run(operations)

    async def aclose(self) -> None:
        return await _runtime.arun(self._close(True))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        _runtime.run(self._close(False))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()


# Existing imports keep naming the attachment, not a second agent runtime.
Agent = Py
