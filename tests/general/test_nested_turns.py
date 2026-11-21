import asyncio
import json
from types import SimpleNamespace

import pytest
from the_framework.agent.models.responses import ResponseItem

from pynteract_agent import Agent


class DelegatingResponses:
    def __init__(self, scripts):
        self.scripts = scripts
        self.requests = []

    async def create(self, **params):
        self.requests.append(params)
        history = [ResponseItem.from_dict(item) for item in params["input"]]
        pending = set()
        for item in history:
            if item.type == "custom_tool_call":
                pending.add(item.call_id)
            elif item.type == "custom_tool_call_output":
                pending.remove(item.call_id)
        assert not pending, "A child received an unresolved parent tool call"
        prompt = next(item.content[0].text for item in reversed(history)
                      if item.type == "message" and item.role == "user")
        code = self.scripts[prompt]
        call_id = str(len(self.requests))

        async def stream():
            yield {"type": "response.output_item.done", "item": {
                "type": "custom_tool_call", "call_id": call_id,
                "name": "run_python_code", "input": code,
            }}
            yield {"type": "response.completed", "response": {}}

        return stream()


def outcomes(history):
    prefix = "Nested turn outcome:\n"
    return [json.loads(item.content[0].text.removeprefix(prefix))
            for item in history if item.type == "message" and item.role == "developer"
            and item.content[0].text.startswith(prefix)]


def make_agent(scripts, **config):
    responses = DelegatingResponses(scripts)
    return Agent(async_client=SimpleNamespace(responses=responses), **config)


@pytest.mark.asyncio
async def test_nested_calls_restore_parent_params_and_keep_histories_replayable():
    agent = make_agent({
        "parent": "first = await py.acall('child', data=py.call_params['data'])\n"
                  "second = await py.acall('child', data=py.call_params['data'])\n"
                  "py.end_turn((first, second, py.call_params['data']))",
        "child": "child_result = await py.acall('grandchild', data=py.call_params['data'])\n"
                 "print('child raw output')\n"
                 "py.end_turn(child_result, summary='child handoff')",
        "grandchild": "py.end_turn(py.call_params['data'], summary='grandchild handoff')",
    })
    turns = []
    agent.events.on("turn.started", turns.append)
    original = object()
    result = await asyncio.wait_for(agent.acall("parent", data=original), 2)
    assert all(item is original for item in result)
    assert len(agent.async_client.responses.requests) == 5
    assert [turn.depth for turn in turns] == [1, 2, 3, 2, 3]
    assert turns[1].parent_session_id == turns[0].session_id
    assert turns[2].parent_session_id == turns[1].session_id
    assert turns[3].parent_session_id == turns[0].session_id
    assert len({r["prompt_cache_key"] for r in agent.async_client.responses.requests}) == 5
    history = agent.session.history
    assert [item.call_id for item in history if item.type.startswith("custom_tool_call")] == ["1", "1"]
    assert [item.content[0].text for item in history
            if item.type == "message" and item.role == "user"] == ["parent"]
    assert outcomes(history) == [
        {"session_id": t.session_id, "depth": 2, "status": "completed", "summary": "child handoff"}
        for t in (turns[1], turns[3])
    ]
    # The second sibling sees the first outcome, not its raw tool calls or outputs.
    second = [ResponseItem.from_dict(item) for item in agent.async_client.responses.requests[3]["input"]]
    assert outcomes(second) == outcomes(history)[:1]
    assert not any(item.type.startswith("custom_tool_call") for item in second)
    assert "child raw output" not in str(history)
    assert "grandchild handoff" not in str(history)
    assert history[-1].call_id == "1"
    with pytest.raises(RuntimeError, match="No programmatic"):
        _ = agent.call_params


@pytest.mark.asyncio
async def test_conversational_subturn_does_not_set_the_parent_result():
    agent = make_agent({
        "parent": "try:\n    await py.aask('child')\nexcept RuntimeError:\n    pass\n"
                  "py.end_turn(py.call_params['data'])",
        "child": "py.end_turn(999)",
    })
    # The child tool cannot access programmatic state belonging to its parent.
    agent.config.max_tool_rounds = 1
    original = object()
    assert await agent.acall("parent", data=original) is original


@pytest.mark.asyncio
async def test_depth_limit_is_recoverable_by_the_parent_script():
    agent = make_agent({
        "parent": "try:\n    await py.acall('child')\nexcept RuntimeError as exc:\n"
                  "    py.end_turn(str(exc))",
    }, max_turn_depth=1)
    result = await asyncio.wait_for(agent.acall("parent"), 2)
    assert "nested turns" in result


@pytest.mark.asyncio
async def test_parent_can_return_normally_after_catching_a_child_failure():
    agent = make_agent({
        "parent": "try:\n    await py.acall('child')\nexcept RuntimeError:\n"
                  "    py.end_turn(py.call_params['data'])",
        "child": "py.end_turn(None)",
    })
    original_create = agent.async_client.responses.create

    async def create(**params):
        if params["input"][-2]["content"][0]["text"] == "child":
            raise RuntimeError("child backend failed")
        return await original_create(**params)

    agent.async_client.responses.create = create
    original = object()
    assert await agent.acall("parent", data=original) is original


@pytest.mark.asyncio
async def test_inherited_background_context_cannot_overwrite_call_result():
    agent = make_agent({
        "parent": "import asyncio\n"
                  "async def background():\n    py.end_turn(999)\n"
                  "try:\n    await asyncio.create_task(background())\n"
                  "except RuntimeError:\n    py.end_turn(42)",
    })
    assert await agent.acall("parent") == 42


@pytest.mark.asyncio
async def test_cross_task_delegation_fails_promptly_instead_of_deadlocking():
    agent = make_agent({
        "parent": "import asyncio\ntry:\n    await asyncio.create_task(py.acall('child'))\n"
                  "except RuntimeError as exc:\n    py.end_turn(str(exc))",
    })
    assert "awaited directly" in await asyncio.wait_for(agent.acall("parent"), 2)


@pytest.mark.asyncio
async def test_cancelling_a_child_unwinds_the_parent_and_allows_another_call():
    agent = make_agent({
        "parent": "await py.acall('child')",
        "ok": "py.end_turn(42)",
    })
    original = agent.async_client.responses.create
    entered = asyncio.Event()

    async def create(**params):
        if params["input"][-2]["content"][0]["text"] == "child":
            entered.set()
            await asyncio.Event().wait()
        return await original(**params)

    agent.async_client.responses.create = create
    task = asyncio.create_task(agent.acall("parent"))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(RuntimeError, match="No programmatic"):
        _ = agent.call_params
    assert agent.session.history[-1].type == "custom_tool_call_output"
    assert await asyncio.wait_for(agent.acall("ok"), 2) == 42


@pytest.mark.asyncio
async def test_child_compaction_stays_local_and_preserves_the_final_handoff(monkeypatch):
    agent = make_agent({
        "parent": "value = await py.acall('child')\npy.end_turn(value)",
        "child": "nested_observation = 42\nprint(nested_observation)",
    })
    original_create = agent.async_client.responses.create

    async def create(**params):
        if any(item["type"] == "compaction" for item in params["input"]):
            async def finish():
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "name": "run_python_code", "call_id": "finish",
                    "input": "py.end_turn(nested_observation, summary='measured 42')",
                }}
                yield {"type": "response.completed", "response": {}}
            return finish()
        stream = await original_create(**params)
        is_child = params["input"][-2]["content"][0]["text"] == "child"

        async def events():
            async for event in stream:
                if is_child and event["type"] == "response.completed":
                    event["response"]["usage"] = {"input_tokens": 95, "output_tokens": 5}
                yield event

        return events()

    compacted = []

    async def compact(**params):
        compacted.append(params)
        return {"id": "compaction-1", "output": [{"type": "compaction", "encrypted_content": "opaque"}]}

    agent.async_client.responses.create = create
    agent.async_client.responses.compact = compact
    from the_framework.agent import Context
    monkeypatch.setattr(Context, "needs_compaction", lambda _, payload: any(
        item["type"] == "custom_tool_call_output" and item.get("output") == "42\n"
        for item in payload["input"]
    ))
    assert await agent.acall("parent") == 42
    assert len(compacted) == 1
    calls = [item for item in agent.session.history if item.type == "custom_tool_call"]
    assert [item.call_id for item in calls] == ["1"]
    assert not any(item.type == "compaction" for item in agent.session.history)
    assert outcomes(agent.session.history)[0]["summary"] == "measured 42"


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_publish_a_success_summary():
    agent = make_agent({
        "parent": "try:\n    await py('child')\nexcept ValueError:\n    py.end_turn(42)",
        "child": "try:\n    py.end_turn(None, summary='success must not escape')\n"
                 "finally:\n    raise ValueError('cleanup failed')",
    })
    assert await agent.acall("parent") == 42
    [outcome] = outcomes(agent.session.history)
    assert outcome["status"] == "interrupted or failed"
    assert "summary" not in outcome
    assert "success must not escape" not in str(agent.session.history)


@pytest.mark.asyncio
async def test_summaries_are_bounded_and_omitting_one_publishes_only_status():
    agent = make_agent({
        "parent": "await py('large')\nawait py('none')\npy.end_turn()",
        "large": "py.end_turn(summary='  ' + 'x' * 2000 + '  ')",
        "none": "py.end_turn()",
    })
    assert await agent.acall("parent") is None
    large, none = outcomes(agent.session.history)
    assert len(large["summary"]) == 1200 and "…" in large["summary"]
    assert none["status"] == "completed" and "summary" not in none
