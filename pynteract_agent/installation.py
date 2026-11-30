"""Attach an agent to a Shell without taking over its runtime or UI."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Any

from pynteract import Shell
from pynteract.context import CAPTURE_STREAMS

from . import _runtime
from .events import ShellCellCompleted
from .models import ShellObservation


_TOOL_ORIGIN = "py.tool"


class Attachment:
    """Own Py's namespace entry, magic, and cell observation subscription."""

    def __init__(self, agent, shell):
        self.agent = agent
        self.owned = shell is None
        self.shell = Shell(silent=False) if shell is None else shell
        self.bind()
        self._namespace_unsubscribers = [
            self.shell.guard_namespace_reset(self.reset_context),
            self.shell.guard_namespace_replacement(self.replace_context),
        ]
        self.unsubscribe = self.shell.observe_cells(self.observe)
        for response in self.shell.history.values():
            self.observe(response, live=False)

    def bind(self):
        self.check_available(self.shell)
        self.shell.update_namespace(py=self.agent)
        self.shell.register_magic(
            self.magic, name="py", mode="both", async_func=self.amagic,
        )
        self.installed_magic = self.shell.magics["py"]

    def reset_context(self):
        return self._namespace_change(self.bind)

    @contextmanager
    def replace_context(self, candidate):
        previous = self.shell.namespace
        if "py" in candidate and candidate["py"] is not self.agent:
            raise ValueError("Py namespace replacement would overwrite: py")

        def rebind():
            self.shell.update_namespace(py=self.agent)
            if previous.get("py") is self.agent:
                del previous["py"]

        with self._namespace_change(rebind, changed=candidate is not previous):
            yield

    @contextmanager
    def _namespace_change(self, rebind, *, changed=True):
        conversation = self.agent._conversation
        # A turn can be active while the Shell itself is idle (awaiting I/O).
        with conversation.exclusive():
            if not changed:
                yield
                return
            generation = self.shell.namespace_generation
            # A recipe initializer can fail. Prepare before touching the Shell.
            replacement = self.agent._build_agent()
            try:
                yield
            finally:
                if self.shell.namespace_generation != generation:
                    rebind()
                    conversation.agent = replacement

    @staticmethod
    def check_available(shell):
        if not hasattr(shell, "cell"):
            raise RuntimeError("Py requires Pynteract 1.4.1 or newer")
        if shell.closed:
            raise RuntimeError("Cannot install Py in a closed Shell")
        occupied = (["py"] if "py" in shell.namespace else [])
        if "py" in shell.magics:
            occupied.append("%py")
        if occupied:
            raise ValueError(f"Py installation would overwrite: {', '.join(occupied)}")

    def magic(self, prompt):
        # Shell.run selects native sync execution even if its host has a loop.
        _runtime.run(self.agent._turn(False, prompt))

    async def amagic(self, prompt):
        await self.agent.aask(prompt)

    def observe(self, response, *, live=True):
        if self.agent.closed or response is None:
            return
        config = self.agent.config
        if not (config.observe_shell_cells if live else config.include_shell_history):
            return
        context = getattr(response, "context", None)
        if context is not None:
            if context.origin == _TOOL_ORIGIN:
                return
            generation = getattr(self.shell, "namespace_generation", None)
            if generation is not None and context.namespace_generation != generation:
                return
        code = (response.input or "").lstrip()
        if code.split(maxsplit=1)[:1] in (["%py"], ["%%py"]):
            return
        observation = self.observation(response)
        self.agent.add_history_item(observation.as_message())
        if live:
            self.agent.events.emit(ShellCellCompleted(
                code=observation.code, output=observation.output, session_id=self.agent.session.id,
                cell_name=context.name if context is not None else None,
                origin=context.origin if context is not None else None,
            ))

    def observation(self, response):
        return ShellObservation.from_response(
            response, output_limit=self.agent.config.max_cell_output,
        )

    @staticmethod
    @contextmanager
    def _separate_tool_capture():
        """Keep child output in its own observation, without silencing Shell hooks."""
        parent_streams = CAPTURE_STREAMS.get()
        if parent_streams is not None:
            for stream in parent_streams:
                stream.flush()
        token = CAPTURE_STREAMS.set(None)
        try:
            yield
        finally:
            CAPTURE_STREAMS.reset(token)

    def execute(self, asynchronous, code):
        if self.agent.closed:
            raise RuntimeError("This agent is closed")
        cell = self.shell.cell(code)
        run = cell.arun if asynchronous else cell.run
        conversation = self.agent._conversation
        turn = conversation.owned_turn() if conversation.current.get() is not None else None
        namespace = turn.namespace if turn is not None else None
        owns_body = turn is not None and turn.tool_cell is None
        if owns_body:
            turn.tool_cell = cell
            turn.summary = None
        separate = owns_body and turn.parent is not None
        try:
            with self._separate_tool_capture() if separate else nullcontext():
                response = yield lambda: run(globals=namespace, origin=_TOOL_ORIGIN)
        finally:
            if owns_body:
                turn.tool_cell = None
        if owns_body and getattr(response, "exited", False):
            self.agent.agent.end_turn(after_current_tool=True)
            if response.exception is None:
                turn.result = response.result
            else:
                turn.exit_error = response.exception
        output = self.observation(response).output
        return "Code executed successfully with no output." if output == "(no output)" else output

    def detach(self):
        # Owned shells cannot be closed from inside their own running cell.
        # Let Shell validate this before changing any attachment state.
        if self.owned and not self.shell.closed:
            self.shell.close()
        if self.shell.namespace.get("py") is self.agent:
            del self.shell.namespace["py"]
        if self.shell.magics.get("py") is self.installed_magic:
            del self.shell.magics["py"]
        for unsubscribe in self._namespace_unsubscribers:
            unsubscribe()
        self.unsubscribe()


def install(shell: Shell, **options: Any):
    """Install Py in ``shell``; repeating without options returns the same agent.

    No client, authentication, model call, input loop, or task is started here.
    """
    from .agent import Py

    if shell.closed:
        raise RuntimeError("Cannot install Py in a closed Shell")
    existing = shell.namespace.get("py")
    if isinstance(existing, Py) and existing.shell is shell and not existing.closed:
        if options:
            raise ValueError("Py is already installed; use py.config to configure it")
        return existing
    return Py(shell=shell, **options)
