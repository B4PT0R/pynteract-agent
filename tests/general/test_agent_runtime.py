import asyncio
from types import SimpleNamespace

import pytest
from codex_backend_sdk import AsyncOpenAI
from pynteract import Shell

from pynteract_agent import Agent


class Event:
    def __init__(self, **payload):
        self.payload = payload

    def model_dump(self):
        return self.payload


class StaticResponses:
    def __init__(self, events):
        self.events = events
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return async_events(self.events)


async def async_events(events):
    for event in events:
        yield event


def client_with(events):
    return SimpleNamespace(
        responses=StaticResponses(events),
        close=lambda: None,
    )


def assistant_events(text="Hello"):
    return [
        Event(type="response.output_text.delta", item_id="message-1", delta=text),
        Event(
            type="response.output_item.done",
            item={
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            },
        ),
        Event(type="response.completed", response={"id": "response-1"}),
    ]


def test_agent_is_installed_in_the_shared_namespace():
    agent = Agent(async_client=client_with([]))

    assert agent.shell.namespace["py"] is agent
    assert "agent" not in agent.shell.namespace
    assert agent.shell.magics["py"].mode == "both"


def test_user_cells_are_recorded_with_their_observed_output():
    agent = Agent(async_client=client_with([]))

    response = agent.shell.run("value = 20 + 22\nvalue", silent=True)

    assert response.stdout == "42\n"
    assert len(agent.session.history) == 1
    text = agent.session.history[0].content[0].text
    assert "value = 20 + 22" in text
    assert "42" in text


def test_long_cell_output_keeps_its_beginning_and_end():
    agent = Agent(async_client=client_with([]), max_cell_output=10)

    agent.shell.run("print('abcdefghijklmnopqrstuvwxyz', end='')", silent=True)

    text = agent.session.history[0].content[0].text
    assert "abcde…wxyz" in text


@pytest.mark.asyncio
async def test_tool_cells_share_state_without_becoming_user_history():
    agent = Agent(async_client=client_with([]))

    output = await agent.arun_python_code("meaning = 6 * 7\nmeaning")

    assert output == "42\n"
    assert agent.shell.namespace["meaning"] == 42
    assert agent.session.history == []


@pytest.mark.asyncio
async def test_py_magic_does_not_redisplay_the_streamed_response():
    agent = Agent(async_client=client_with(assistant_events("Hi")))
    seen = []
    agent.events.on("*", seen.append)

    response = await agent.shell.arun("%py say hello", silent=True)

    assert response.exception is None
    assert response.stdout == response.stderr == ""
    assert [event.text for event in seen if event.type == "text.delta"] == ["Hi"]
    assert [item.type for item in agent.session.history] == ["message", "message"]
    assert agent.session.history[0].content[0].text == "say hello"
    assert [event.type for event in seen] == [
        "turn.started",
        "text.delta",
        "context.usage.updated",
        "turn.completed",
    ]
    assert all(not event.type.startswith("response.") for event in seen)


def test_installation_does_not_construct_a_default_client(monkeypatch):
    from the_framework.agent.runtime import backend

    def unexpected():
        pytest.fail("installation must not construct a model client")

    monkeypatch.setattr(backend, "OpenAI", unexpected)
    monkeypatch.setattr(backend, "AsyncOpenAI", unexpected)
    with Agent():
        pass



def test_existing_post_run_hook_is_composed():
    seen = []

    def existing_hook(response):
        seen.append(response.input)
        return response

    shell = Shell(silent=True, post_run_hook=existing_hook)
    agent = Agent(async_client=client_with([]), shell=shell)

    agent.shell.run("x = 1", silent=True)

    assert seen == ["x = 1"]
    assert len(agent.session.history) == 1


@pytest.mark.asyncio
async def test_failed_response_stream_becomes_an_agent_error(capsys):
    agent = Agent(
        async_client=client_with(
            [Event(type="response.failed", response={"error": {"message": "backend exploded"}})]
        ),
    )
    seen = []
    agent.events.on("turn.failed", seen.append)

    with pytest.raises(RuntimeError, match="backend exploded"):
        await agent.aask("hello")
    assert capsys.readouterr() == ("", "")
    assert "backend exploded" in seen[0].error
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_async_python_tool_supports_top_level_await_and_shared_state():
    agent = Agent(async_client=client_with([]))

    output = await agent.arun_python_code(
        "import asyncio\nawait asyncio.sleep(0)\nasync_value = 6 * 7\nasync_value"
    )

    assert output == "42\n"
    assert agent.shell.namespace["async_value"] == 42
    assert agent.session.history == []


@pytest.mark.asyncio
async def test_default_client_is_native_async_and_closes_asynchronously():
    agent = Agent()
    client = agent.async_client
    assert isinstance(client, AsyncOpenAI)
    await agent.aclose()
    assert client.is_closed()


class BlockingStream:
    def __init__(self):
        self.started = asyncio.Event()
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.started.set()
        await asyncio.Event().wait()
        raise StopAsyncIteration

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_cancelling_a_turn_closes_its_response_stream():
    stream = BlockingStream()

    async def create(**_kwargs):
        return stream

    agent = Agent(
        async_client=SimpleNamespace(
            responses=SimpleNamespace(create=create),
            close=lambda: None,
        ),
    )
    task = asyncio.create_task(agent.aask("wait"))
    await stream.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stream.closed
