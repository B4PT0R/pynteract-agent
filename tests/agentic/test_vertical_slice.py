"""Empirical checks for the evolving shape of the complete interaction loop."""

from io import StringIO
from types import SimpleNamespace

import pytest

from pynteract_agent import Agent, TerminalRenderer
from the_framework.agent.context.builder import Context


class Event:
    def __init__(self, **payload):
        self.payload = payload

    def model_dump(self):
        return self.payload


class ScriptedResponses:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return async_events(self.turns.pop(0))


async def async_events(events):
    for event in events:
        yield event


@pytest.mark.asyncio
async def test_model_can_execute_python_then_continue_its_turn():
    responses = ScriptedResponses(
        [
            [
                Event(
                    type="response.output_item.done",
                    item={
                        "type": "custom_tool_call",
                        "name": "run_python_code",
                        "call_id": "call-1",
                        "input": "answer = 6 * 7\nanswer",
                    },
                ),
                Event(type="response.completed", response={"id": "response-1"}),
            ],
            [
                Event(type="response.output_text.delta", item_id="message-1", delta="The answer is "),
                Event(type="response.output_text.delta", item_id="message-1", delta="42."),
                Event(
                    type="response.output_item.done",
                    item={
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "The answer is 42."}
                        ],
                    },
                ),
                Event(type="response.completed", response={"id": "response-2"}),
            ],
        ]
    )
    output = StringIO()
    client = SimpleNamespace(responses=responses, close=lambda: None)
    agent = Agent(async_client=client)
    agent.events.on("*", TerminalRenderer(output=output))
    seen = []
    agent.events.on("*", seen.append)

    reply = await agent.aask("Compute 6 * 7 in our session")

    assert reply == "The answer is 42."
    assert output.getvalue() == "The answer is 42.\n"
    assert agent.shell.namespace["answer"] == 42
    assert [item.type for item in agent.session.history] == [
        "message",
        "custom_tool_call",
        "custom_tool_call_output",
        "message",
    ]
    assert agent.session.history[2].output == "42\n"
    assert len(responses.calls) == 2
    assert responses.calls[1]["input"][:-1] == Context.project(agent.session.history[:3])
    assert [event.type for event in seen] == [
        "turn.started",
        "context.usage.updated",
        "tool.started",
        "tool.completed",
        "text.delta",
        "text.delta",
        "context.usage.updated",
        "turn.completed",
    ]
