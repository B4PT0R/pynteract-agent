from types import SimpleNamespace

import pytest

from pynteract_agent import Py
from the_framework.agent import Agent, AgentSpec, CustomTool, Session


def output_item(item):
    return {"type": "response.output_item.done", "item": item}


def python(code, call_id):
    return output_item({"type": "custom_tool_call", "name": "run_python_code",
                        "call_id": call_id, "input": code})


@pytest.mark.asyncio
async def test_recipe_builds_one_agent_for_root_and_subturns():
    requests, agents = [], []

    def initialize(agent):
        agents.append(agent)
        agent.add_tool(CustomTool.from_function(str.upper, name="recipe_tool"))

    spec = AgentSpec(name="lab", configuration={"model": "scripted"}, initializers=(initialize,))
    session = Session()

    async def create(**payload):
        requests.append(payload)
        index = len(requests)

        async def stream():
            if index == 1:
                yield python("result = await py('inner', item=py.call_params['item'])\npy.end_turn(result)", "outer")
            elif index == 2:
                yield python("py.end_turn(py.call_params['item'])", "inner")
            elif index == 3:
                yield output_item({"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "done"},
                ]})
            yield {"type": "response.completed", "response": {}}

        return stream()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    async with Py(session, spec=spec, async_client=client) as py:
        root = py.agent
        assert type(root) is Agent and root.session is session
        original = object()
        assert await py("outer", item=original) is original
        assert await py.ask("another turn") == "done"
        assert await py.generate() == ""
        assert py.agent is root
        assert agents == [root]
        assert not any(item.get("call_id") == "inner" for item in session.history)
        for request in requests:
            assert request["model"] == "scripted"
            assert {tool["name"] for tool in request["tools"]} == {"recipe_tool", "run_python_code"}
