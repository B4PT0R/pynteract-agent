from types import SimpleNamespace

import pytest

from pynteract_agent import Agent


class Responses:
    def __init__(self, code):
        self.code = code
        self.calls = []

    async def create(self, **params):
        self.calls.append(params)
        tool_round = params["input"][-2]["type"] == "message"

        async def stream():
            if tool_round:
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "name": "run_python_code",
                    "call_id": f"call-{len(self.calls)}", "input": self.code,
                }}
            yield {"type": "response.completed", "response": {}}

        return stream()


def agent_for(code):
    return Agent(async_client=SimpleNamespace(responses=Responses(code)))


@pytest.mark.asyncio
async def test_programmatic_call_returns_original_object_and_cleans_up():
    agent = agent_for("py.end_turn(py.call_params['data'])")
    data = object()
    result = await agent.acall("return my data", data=data)
    assert result is data
    assert len(agent.async_client.responses.calls) == 1
    request = agent.async_client.responses.calls[0]
    assert "py.end_turn" in request["instructions"]
    assert '"call_param_names":["data"]' in request["input"][-1]["content"][0]["text"]
    assert [item.type for item in agent.session.history] == [
        "message", "custom_tool_call", "custom_tool_call_output",
    ]
    with pytest.raises(RuntimeError, match="No programmatic"):
        _ = agent.call_params
    with pytest.raises(RuntimeError, match="No programmatic"):
        agent.end_turn(data)


@pytest.mark.asyncio
async def test_none_is_an_explicit_result():
    agent = agent_for("py.end_turn()")
    assert await agent.acall("return None") is None
    assert len(agent.async_client.responses.calls) == 1


@pytest.mark.asyncio
async def test_end_turn_unwinds_the_cell_and_emits_completion():
    agent = agent_for(
        "try:\n"
        "    py.end_turn(result=py.call_params['data'])\n"
        "except Exception:\n"
        "    caught = True\n"
        "finally:\n"
        "    cleaned = True\n"
        "    print('cleanup ran')\n"
        "unreachable = True\n"
    )
    seen = []
    agent.events.on("*", seen.append)
    data = object()
    assert await agent.acall("compute", data=data) is data
    run = agent.shell.cell_runs[-1]
    assert run.status == "completed" and run.response.exited
    assert run.written == ("cleaned",)
    assert run.response.stdout == "cleanup ran\n"
    assert len(agent.async_client.responses.calls) == 1
    assert [event.type for event in seen][-2:] == ["tool.completed", "turn.completed"]
    assert agent.session.history[-1].output == "cleanup ran\n"


@pytest.mark.asyncio
async def test_finally_failure_replaces_return_and_keeps_the_tool_output():
    agent = agent_for("try:\n    py.end_turn(42)\nfinally:\n    raise ValueError('cleanup failed')")
    with pytest.raises(ValueError, match="cleanup failed"):
        await agent.acall("compute")
    run = agent.shell.cell_runs[-1]
    assert run.status == "failed" and run.response.result is None
    assert "cleanup failed" in agent.session.history[-1].output
    assert len(agent.async_client.responses.calls) == 1
    agent.async_client.responses.code = "py.end_turn()"
    assert await agent.acall("retry") is None


@pytest.mark.asyncio
async def test_missing_result_is_an_error():
    agent = agent_for("pass")
    with pytest.raises(RuntimeError, match="without calling"):
        await agent.acall("return something")


@pytest.mark.asyncio
async def test_successive_calls_keep_their_parameters_and_results_separate():
    agent = agent_for("py.end_turn(py.call_params['data'])")
    first, second = object(), object()
    results = [await agent.acall("first", data=first),
               await agent.acall("second", data=second)]
    assert results[0] is first
    assert results[1] is second


@pytest.mark.asyncio
async def test_failure_propagates_and_releases_call_context():
    agent = agent_for("pass")

    async def fail(**params):
        raise ValueError("backend unavailable")

    agent.async_client.responses.create = fail
    with pytest.raises(ValueError, match="backend unavailable"):
        await agent.acall("compute", data=object())
    with pytest.raises(RuntimeError, match="No programmatic"):
        _ = agent.call_params
