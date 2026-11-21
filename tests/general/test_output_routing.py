"""Agent events are separate from Python capture and stream delivery."""
from io import StringIO
from types import SimpleNamespace

import pytest
from pynteract import Shell

from pynteract_agent import Agent, TerminalRenderer
from pynteract_agent.events import TextDelta, ToolStarted, TurnCompleted, TurnFailed


class Responses:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.round = 0

    async def create(self, **_params):
        self.round += 1
        turn_round = self.round

        async def stream():
            if self.fail:
                yield {"type": "response.failed", "response": {"error": {"message": "backend failed"}}}
                return
            yield {"type": "response.output_text.delta", "item_id": "message-1", "delta": "Py speaks"}
            if turn_round == 1:
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "name": "run_python_code",
                    "call_id": "python", "input": "import sys\nprint('Python')\nprint('error', file=sys.stderr)",
                }}
            yield {"type": "response.completed", "response": {}}

        return stream()


@pytest.mark.parametrize("silent", [False, True])
@pytest.mark.parametrize("renderer", [False, True])
@pytest.mark.asyncio
async def test_cell_contains_only_python_with_opt_in_host_presentation(silent, renderer, capsys):
    stdout, stderr, seen = [], [], []
    host_output = StringIO()
    with Shell(
        silent=not silent,
        stdout_hook=lambda data, _: stdout.append(data),
        stderr_hook=lambda data, _: stderr.append(data),
    ) as shell:
        py = Agent(shell=shell, async_client=SimpleNamespace(responses=Responses()))
        py.events.on("*", seen.append)
        if renderer:
            py.events.on("*", TerminalRenderer(output=host_output))
        response = await shell.arun("reply = await py.aask('work')", silent=silent)
        assert response.exception is None
        assert response.stdout == "Python\n"
        assert response.stderr == "error\n"
        assert ''.join(stdout) == ("" if silent else response.stdout)
        assert ''.join(stderr) == ("" if silent else response.stderr)
        assert host_output.getvalue() == ("Py speaks\nPy speaks\n" if renderer else "")
        assert [event.text for event in seen if event.type == "text.delta"] == ["Py speaks"] * 2
        outputs = [item.output for item in py.session.history
                   if item.type == "custom_tool_call_output"]
        assert len(outputs) == 1
        assert "Python" in outputs[0]
        assert "Py speaks" not in outputs[0]
        assert capsys.readouterr() == ("", "")
        await py.aclose()


@pytest.mark.asyncio
async def test_python_can_explicitly_print_the_agent_reply():
    with Shell(silent=True) as shell:
        py = Agent(shell=shell, async_client=SimpleNamespace(responses=Responses()))
        response = await shell.arun("print(await py.aask('work'))")
        assert response.stdout == "Python\nPy speaksPy speaks\n"
        await py.aclose()


@pytest.mark.asyncio
async def test_failed_turn_is_an_event_not_a_python_stream(capsys):
    seen = []
    with Shell(silent=True) as shell:
        py = Agent(shell=shell, async_client=SimpleNamespace(responses=Responses(fail=True)))
        py.events.on("turn.failed", seen.append)
        response = await shell.arun("try:\n    await py.aask('work')\nexcept RuntimeError:\n    pass")
        assert response.exception is None
        assert response.stdout == response.stderr == ""
        assert "backend failed" in seen[0].error
        assert capsys.readouterr() == ("", "")
        await py.aclose()


def test_renderer_streams_flushes_and_finishes_without_duplicate_newlines():
    output, errors = StringIO(), StringIO()
    render = TerminalRenderer(output=output, errors=errors)
    render(TextDelta(text="hello"))
    assert output.getvalue() == "hello"
    render(ToolStarted(name="python", call_id="one", input="pass"))
    render(TextDelta(text="done\n"))
    render(TurnCompleted(text="hello done"))
    render(TurnFailed(error="failure"))
    render.finish()
    assert output.getvalue() == "hello\ndone\n"
    assert errors.getvalue() == "failure\n"


@pytest.mark.asyncio
async def test_terminal_interact_attaches_and_removes_its_renderer(monkeypatch, capsys):
    py = Agent(async_client=SimpleNamespace(responses=Responses()))

    async def interact():
        response = await py.shell.arun("reply = await py.aask('work')", silent=True)
        assert response.stdout == "Python\n"
        return 0

    monkeypatch.setattr(py.shell, "ainteract", interact)
    assert await py.ainteract() == 0
    assert capsys.readouterr().out == "Py speaks\nPy speaks\n"
    await py.aask("no presentation now")
    assert capsys.readouterr() == ("", "")
    await py.aclose()
