"""Concurrent model turns must not turn into concurrent Shell cells."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from the_framework.agent.models.responses import ResponseItem

from pynteract_agent import Agent


class Backend:
    def __init__(self):
        self.scripts = {}
        self.requests = {}
        self.started = []
        self.closed = []
        self.hooks = {}

    async def create(self, **params):
        history = [ResponseItem.from_dict(item) for item in params["input"]]
        calls = {item.call_id for item in history if item.type == "custom_tool_call"}
        outputs = {item.call_id for item in history if item.type == "custom_tool_call_output"}
        assert calls == outputs
        users = [item.content[0].text for item in history
                 if item.type == "message" and item.role == "user"]
        prompt = users[-1]
        assert prompt not in self.requests
        self.requests[prompt] = users
        self.started.append((prompt, asyncio.current_task()))

        async def stream():
            try:
                if prompt in self.hooks:
                    await self.hooks[prompt]()
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "call_id": prompt,
                    "name": "run_python_code", "input": self.scripts[prompt],
                }}
                yield {"type": "response.completed", "response": {}}
            finally:
                self.closed.append(prompt)

        return stream()

    def agent(self, **config):
        return Agent(async_client=SimpleNamespace(responses=self), max_tool_rounds=1, **config)


@pytest.mark.asyncio
async def test_gather_forks_model_tasks_but_relays_cells_and_joins_outcomes_in_request_order():
    backend = Backend()
    ran_b = asyncio.Event()
    order = []
    original = object()
    backend.hooks["A"] = ran_b.wait
    backend.scripts.update({
        "parent": (
            "import asyncio\n"
            "parent_task = asyncio.current_task()\n"
            "pair = await py.gather(py.request('A', data=original), py.request('B', data=original))\n"
            "assert py.call_params['parent_data'] is original\n"
            "py.end_turn(pair)"
        ),
        "B": (
            "assert asyncio.current_task() is parent_task\n"
            "assert py.agent is framework_agent and py.session is not root_session\n"
            "assert py.call_params['data'] is original\n"
            "branch_note = 'B only'\n"
            "order.append('B')\n"
            "ran_b.set()\n"
            "py.end_turn(py.call_params['data'], summary='B done')"
        ),
        "A": (
            "assert asyncio.current_task() is parent_task\n"
            "assert py.agent is framework_agent and py.session is not root_session\n"
            "assert py.call_params['data'] is original\n"
            "try:\n"
            "    branch_note\n"
            "except NameError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('sibling binding leaked')\n"
            "async def background():\n"
            "    py.end_turn('must not be selected')\n"
            "try:\n"
            "    await asyncio.create_task(background())\n"
            "except RuntimeError:\n"
            "    order.append('A')\n"
            "value = await py('direct', again=py.call_params['data'])\n"
            "py.end_turn(value, summary='A done')"
        ),
        "direct": "assert asyncio.current_task() is parent_task\n"
                  "py.end_turn(py.call_params['again'])",
    })
    completed = []
    async with backend.agent() as py:
        py.events.on("turn.completed", completed.append)
        py.shell.update_namespace(original=original, order=order, ran_b=ran_b,
                                  framework_agent=py.agent, root_session=py.session)
        assert await asyncio.wait_for(py("parent", parent_data=original), 2) == (original, original)
        tasks = dict(backend.started)
        assert len({tasks["parent"], tasks["A"], tasks["B"]}) == 3
        assert tasks["direct"] is tasks["parent"]
        assert order == ["B", "A"]
        assert backend.requests["A"] == ["parent", "A"]
        assert backend.requests["B"] == ["parent", "B"]
        assert backend.requests["direct"] == ["parent", "A", "direct"]
        history = py.session.history
        assert [item.call_id for item in history if item.type.startswith("custom_tool_call")] == [
            "parent", "parent",
        ]
        assert [item.content[0].text for item in history
                if item.type == "message" and item.role == "user"] == ["parent"]
        outcomes = [json.loads(item.content[0].text.split("\n", 1)[1]) for item in history
                    if item.type == "message" and item.content[0].text.startswith("Nested turn outcome:\n")]
        assert [item["summary"] for item in outcomes] == ["A done", "B done"]
        depth_two = [event.session_id for event in completed if event.depth == 2]
        assert [item["session_id"] for item in outcomes] == depth_two[::-1]
        assert len({event.session_id for event in completed}) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_parent", [False, True])
async def test_gather_unwinds_an_inflight_python_tool_without_merging(cancel_parent):
    backend = Backend()
    cell_started = asyncio.Event()
    cell_exited = asyncio.Event()
    fail = asyncio.Event()
    slow_stream_started = asyncio.Event()

    async def other_stream():
        slow_stream_started.set()
        await fail.wait()
        raise ValueError("branch failed")

    backend.hooks["other"] = other_stream
    backend.scripts.update({
        "parent": (
            "try:\n"
            "    await py.gather(py.request('cell'), py.request('other'))\n"
            "except* ValueError as error:\n"
            "    py.end_turn(str(error.exceptions[0]))"
        ),
        "cell": (
            "try:\n"
            "    cell_started.set()\n"
            "    await wait_forever.wait()\n"
            "finally:\n"
            "    cell_exited.set()"
        ),
        "other": "must_not_run = True",
        "retry": "py.end_turn(42)",
    })
    async with backend.agent() as py:
        py.shell.update_namespace(cell_started=cell_started, cell_exited=cell_exited,
                                  wait_forever=asyncio.Event())
        task = asyncio.create_task(py("parent"))
        try:
            await asyncio.wait_for(cell_started.wait(), 2)
            await asyncio.wait_for(slow_stream_started.wait(), 2)
            if cancel_parent:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            else:
                fail.set()
                assert await asyncio.wait_for(task, 2) == "branch failed"
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert cell_exited.is_set()
        assert set(backend.closed) == {"cell", "other", "parent"}
        assert "must_not_run" not in py.shell.namespace
        assert [item.call_id for item in py.session.history
                if item.type == "custom_tool_call_output"] == ["parent"]
        assert await asyncio.wait_for(py("retry"), 2) == 42


@pytest.mark.asyncio
async def test_gather_requires_an_active_async_turn_and_honors_depth_limit():
    backend = Backend()
    backend.scripts["parent"] = (
        "assert await py.gather() == ()\n"
        "try:\n"
        "    await py.gather(py.request('unreachable'))\n"
        "except RuntimeError as error:\n"
        "    py.end_turn(str(error))"
    )
    async with backend.agent(max_turn_depth=1) as py:
        with pytest.raises(RuntimeError, match="active agent turn"):
            await py.gather(py.request("unreachable"))
        assert "nested turns" in await py("parent")
        assert list(backend.requests) == ["parent"]


@pytest.mark.asyncio
async def test_native_delegation_produces_a_cell_that_replays_without_the_model():
    backend = Backend()
    model_cell = 'above = [n for n in samples if n > threshold]\nabove'
    backend.scripts.update({
        'make a view': (
            'samples = py.call_params["data"]\n'
            'threshold = 2\n'
            'def view_threshold(): return threshold\n'
            'view, echoed = await py("delegate the filter")\n'
            'assert threshold == 2 and echoed is samples\n'
            'py.end_turn((view, echoed, view_threshold))'
        ),
        'delegate the filter': (
            'assert view_threshold() == 2\n'
            'threshold = 3\n'
            f'view = py.shell.cell({model_cell!r})\n'
            'assert (await view.arun(globals=globals())).result == [4]\n'
            'py.end_turn((view, samples))'
        ),
    })
    samples = [1, 2, 3, 4]
    async with backend.agent() as py:
        shell = py.shell
        shell.update_namespace(data=samples)
        caller = shell.cell('result = await py("make a view", data=data)\nresult')
        result = await caller.arun()
        assert result.exception is None, result.stderr
        view, echoed, get_threshold = result.result
        assert echoed is samples and get_threshold() == 2
        assert 'samples' not in shell.namespace and 'threshold' not in shell.namespace
        assert caller.children[0].children[0].children == (view,)
        initial = next(run for run in shell.cell_runs if run.cell is view)
        assert initial.context.parent_run_id is not None
        calls = len(backend.started)
        replay = await view.arun(inputs={'samples': samples, 'threshold': 1}, cause='slider: 3 → 1')
        assert replay.result == [2, 3, 4]
        assert len(backend.started) == calls == 2
        assert replay.context.cell_id == initial.context.cell_id
        assert replay.context.parent_run_id is None
        assert replay.context.cause == 'slider: 3 → 1'
        assert shell.cell_runs[-1].written == ('above',)


@pytest.mark.asyncio
async def test_nested_gather_can_fork_again_while_the_outer_relay_is_busy():
    backend = Backend()
    backend.scripts.update(
        parent='py.end_turn(await py.gather(py.request("A"), py.request("B")))',
        A='origin = "A"\npy.end_turn(await py.gather(py.request("A1"), py.request("A2")))',
        A1='py.end_turn(origin + "1")',
        A2='py.end_turn(origin + "2")',
        B='py.end_turn("B")',
    )
    async with backend.agent() as py:
        assert await asyncio.wait_for(py('parent'), 2) == (('A1', 'A2'), 'B')


@pytest.mark.asyncio
@pytest.mark.parametrize('self_cancel', [False, True])
async def test_gather_releases_the_busy_shell_on_deadline_or_branch_cancellation(self_cancel):
    backend = Backend()
    entered, exited, sibling_ready, release = (asyncio.Event() for _ in range(4))

    async def ready():
        await entered.wait()
        sibling_ready.set()
        if self_cancel:
            raise asyncio.CancelledError

    backend.hooks['sibling'] = ready
    backend.scripts.update(
        parent=(
            'try:\n'
            f'    await py.gather(py.request("waiting"), py.request("sibling"), timeout={None if self_cancel else 0.25!r})\n'
            'except TimeoutError:\n'
            '    py.end_turn("deadline")'
        ),
        waiting='try:\n    entered.set()\n    await release.wait()\nfinally:\n    exited.set()',
        sibling='release.set()\npy.end_turn(None)',
        retry='py.end_turn(42)',
    )
    async with backend.agent() as py:
        py.shell.update_namespace(entered=entered, exited=exited, release=release)
        if self_cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(py('parent'), 2)
        else:
            assert await asyncio.wait_for(py('parent'), 2) == 'deadline'
        assert sibling_ready.is_set() and exited.is_set() and not release.is_set()
        assert set(backend.closed) == {'parent', 'waiting', 'sibling'}
        assert not any(item.type == 'custom_tool_call' and item.call_id != 'parent'
                       for item in py.session.history)
        assert await asyncio.wait_for(py('retry'), 2) == 42


@pytest.mark.asyncio
async def test_failed_batch_does_not_publish_an_already_completed_outcome():
    backend = Backend()
    done = asyncio.Event()
    shared = []

    async def fail_after_first_completion():
        await done.wait()
        raise ValueError("late failure")

    backend.hooks["failed branch"] = fail_after_first_completion
    backend.scripts.update({
        "parent": (
            "shared = py.call_params['shared']\n"
            "try:\n"
            "    await py.gather(py.request('ok branch', shared=shared), py.request('failed branch'))\n"
            "except* ValueError:\n"
            "    assert shared == ['mutated']\n"
            "    py.end_turn(42)"
        ),
        "ok branch": (
            "py.call_params['shared'].append('mutated')\n"
            "py.end_turn(None, summary='must not join')"
        ),
    })
    async with backend.agent() as py:
        def completed(event):
            if event.depth == 2:
                done.set()

        py.events.on("turn.completed", completed)
        assert await asyncio.wait_for(py("parent", shared=shared), 2) == 42
        assert done.is_set()
        assert shared == ["mutated"]
        assert "Nested turn outcome:" not in str(py.session.history)
        assert "must not join" not in str(py.session.history)
