import json
from types import SimpleNamespace

import pytest

from pynteract_agent import Agent


class Responses:
    def __init__(self):
        self.requests = []

    async def create(self, **params):
        self.requests.append(params)
        round_number = len(self.requests)

        async def stream():
            if round_number <= 2:
                code = ("nested = await py('child', value=42)" if round_number == 1
                        else "print('private output')\npy.end_turn(py.call_params['value'], summary='handoff 42')")
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "call_id": str(round_number),
                    "name": "run_python_code", "input": code,
                }}
            yield {"type": "response.completed", "response": {}}

        return stream()


def contexts(items):
    return [json.loads(item["content"][0]["text"].splitlines()[1])
            for item in items if item["type"] == "message"
            and item["role"] == "developer"
            and item["content"][0]["text"].startswith('<context_provider name="execution_context"')]


@pytest.mark.asyncio
async def test_system_prompt_and_existing_prefixes_stay_stable_across_self_calls():
    responses = Responses()
    async with Agent(async_client=SimpleNamespace(responses=responses)) as py:
        await py.ask("parent")
        await py.ask("next task")

        first, child, resumed, next_turn = responses.requests
        assert all(request["instructions"] == first["instructions"]
                   and "py.end_turn" in request["instructions"]
                   for request in responses.requests)
        prefix = first["input"][:-1]
        assert child["input"][:len(prefix)] == prefix
        assert resumed["input"][:len(prefix)] == prefix
        assert next_turn["input"][:len(resumed["input"]) - 1] == resumed["input"][:-1]
        assert contexts(child["input"])[-1]["call_param_names"] == ["value"]
        assert [item["active_task"] for item in contexts(resumed["input"])] == ["parent"]
        assert [item["call_id"] for item in resumed["input"]
                if item["type"].startswith("custom_tool_call")] == ["1", "1"]
        assert "handoff 42" in str(resumed["input"])
        assert "private output" not in str(resumed["input"])
        assert contexts(next_turn["input"])[-1]["active_task"] == "next task"
        assert py.shell.namespace["nested"] == 42


@pytest.mark.asyncio
async def test_tool_rounds_do_not_append_redundant_execution_context_messages():
    responses = Responses()
    # Disable delegation in the first step, keeping two plain tool rounds.
    original = responses.create

    async def create(**params):
        stream = await original(**params)

        async def events():
            async for event in stream:
                if event["type"] == "response.output_item.done":
                    event["item"]["input"] = "value = 42"
                yield event

        return events()

    responses.create = create
    async with Agent(async_client=SimpleNamespace(responses=responses)) as py:
        await py.ask("work")
        assert len(responses.requests) == 3
        assert all(len(contexts(request["input"])) == 1
                   for request in responses.requests)
        for before, after in zip(responses.requests, responses.requests[1:]):
            assert after["input"][:len(before["input"]) - 1] == before["input"][:-1]
        assert not contexts(py.agent.context.project(py.session.history))
