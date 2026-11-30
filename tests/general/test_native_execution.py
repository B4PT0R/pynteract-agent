"""The two native paths obey one conversation/namespace/lifecycle contract."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
from the_framework.agent.models.responses import ResponseItem
from pynteract import Shell

from pynteract_agent import Agent, install
from the_framework.agent import Context, CustomTool


class FalsyError(RuntimeError):
    def __bool__(self):
        return False


def completed():
    return {"type": "response.completed", "response": {}}


def tool(code, call_id="python", name="run_python_code"):
    return {"type": "response.output_item.done", "item": {
        "type": "custom_tool_call", "call_id": call_id, "name": name, "input": code,
    }}


class Responses:
    """Share scripts, not transport, between blocking and async fake clients."""
    def __init__(self, *rounds):
        self.rounds = list(rounds)
        self.requests = []
        self.stream_closes = 0
        self.compactions = []

    def create(self, **params):
        self.requests.append(params)
        events = self.rounds.pop(0)

        def stream():
            try:
                for event in events:
                    if isinstance(event, BaseException):
                        raise event
                    yield event
            finally:
                self.stream_closes += 1
        return stream()

    async def acreate(self, **params):
        stream = self.create(**params)

        async def events():
            try:
                for event in stream:
                    yield event
            finally:
                stream.close()
        return events()

    def compact(self, **params):
        self.compactions.append(params)
        return {"id": "compaction-1", "output": [{"type": "compaction", "encrypted_content": "opaque"}]}

    async def acompact(self, **params):
        return self.compact(**params)

    def client(self, asynchronous):
        return SimpleNamespace(responses=SimpleNamespace(
            create=self.acreate if asynchronous else self.create,
            compact=self.acompact if asynchronous else self.compact,
        ))


def make_agent(asynchronous, responses, **kwargs):
    return Agent(**{"async_client" if asynchronous else "client": responses.client(asynchronous)}, **kwargs)


async def invoke(asynchronous, py, method, *args, **kwargs):
    operation = getattr(py, method)
    if asynchronous:
        return await operation(*args, **kwargs)
    return await asyncio.to_thread(operation, *args, **kwargs)


def assert_replayable(history):
    history = [ResponseItem.from_dict(item) if type(item) is dict else item for item in history]
    pending = set()
    for item in history:
        if item.type == "custom_tool_call":
            pending.add(item.call_id)
        elif item.type == "custom_tool_call_output":
            assert item.call_id in pending
            pending.remove(item.call_id)
    assert not pending


def test_sync_magic_and_nested_calls_run_without_any_event_loop():
    original = object()
    responses = Responses(
        [tool("part = py('child', data=py.call_params['data'])\npy.end_turn(part)", "parent"), completed()],
        [tool("print('child only')\npy.end_turn(py.call_params['data'], summary='sync handoff')",
              "child"), completed()],
        [{"type": "response.output_text.delta", "item_id": "message-1", "delta": "hello"}, completed()],
    )
    with Shell(namespace={"original": original}, silent=True) as shell:
        py = make_agent(False, responses, shell=shell)
        seen = []
        py.events.on("*", seen.append)
        assert shell.run("result = py('parent', data=original)").exception is None
        assert shell.namespace["result"] is original
        assert shell.run("%py\thello").exception is None
        assert [item.content[0].text for item in py.session.history
                if item.type == "message" and item.role == "user"][-1] == "hello"
        assert_replayable(py.session.history)
        parent, child = [event for event in seen if event.type == "tool.started"]
        assert parent.depth == 1 and child.depth == 2
        assert child.parent_session_id == parent.session_id
        assert parent.session_id != child.session_id
        assert "sync handoff" in str(py.session.history)
        assert "child only" not in str(py.session.history)
        assert any(event.type == "tool.completed" and event.call_id == "child"
                   and event.output == "child only\n" for event in seen)
        assert responses.stream_closes == 3
        py.close()
        assert not shell.closed
        assert shell.namespace["original"] is original


@pytest.mark.asyncio
async def test_one_agent_alternates_native_modes_and_preserves_identity():
    original = []
    sync = Responses([tool("py.end_turn(py.call_params['data'])"), completed()])
    async_ = Responses([tool("import asyncio\nawait asyncio.sleep(0)\npy.end_turn(py.call_params['data'])", "async"), completed()])
    with Shell(silent=True) as shell:
        py = Agent(shell=shell, client=sync.client(False), async_client=async_.client(True))
        assert await asyncio.to_thread(py, "same", data=original) is original
        assert await py("same again", data=original) is original
        assert sync.requests[0]["instructions"] == async_.requests[0]["instructions"]
        assert '"mode":"synchronous"' in sync.requests[0]["input"][-1]["content"][0]["text"]
        assert '"mode":"asynchronous"' in async_.requests[0]["input"][-1]["content"][0]["text"]
        assert sync.requests[0]["prompt_cache_key"] == async_.requests[0]["prompt_cache_key"]
        assert_replayable(py.session.history)
        await py.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_script_reuses_an_opaque_callable_returned_by_a_subturn(asynchronous):
    class Opaque:
        def __repr__(self):
            raise AssertionError("opaque input must not be rendered")

    token = Opaque()
    wait = "await " if asynchronous else ""
    responses = Responses(
        [tool(f"use = {wait}py('build function', token=py.call_params['token'])\n"
              "assert use(5)[1] is py.call_params['token']\npy.end_turn(use)", "parent"), completed()],
        [tool("def make(token):\n"
              "    def use(x):\n        return x * 2, token\n"
              "    return use\n"
              "py.end_turn(make(py.call_params['token']))", "child"), completed()],
    )
    with Shell(namespace={"token": token}, silent=True) as shell:
        py = make_agent(asynchronous, responses, shell=shell, observe_shell_cells=False)
        run = shell.arun if asynchronous else shell.run
        try:
            code = f"use = {wait}py('delegate', token=token)"
            response = await run(code) if asynchronous else run(code)
            assert response.exception is None, response.stderr
            use = shell.namespace["use"]
            child = next(run for run in shell.cell_runs if run.cell.code.startswith("def make"))
            assert use is child.response.result
            for x in (21, -3):
                doubled, original = use(x)
                assert doubled == 2 * x and original is token
            assert len(responses.requests) == 2
            assert "def make" not in str(py.session.history)
            assert_replayable(py.session.history)
        finally:
            await py.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError("broken"), FalsyError("false-valued exception"), KeyboardInterrupt(), None])
async def test_stream_failure_or_missing_completion_closes_stream_and_repairs_history(asynchronous, failure):
    responses = Responses(
        [tool("should_not_run = True", "first"), tool("should_not_run = True", "second")]
        + ([failure] if failure is not None else []),
        [tool("py.end_turn(42)", "retry"), completed()],
    )
    py = make_agent(asynchronous, responses)
    seen = []
    py.events.on("*", seen.append)
    with pytest.raises(type(failure) if failure is not None else RuntimeError):
        await invoke(asynchronous, py, "ask", "fail")
    assert "should_not_run" not in py.shell.namespace
    assert responses.stream_closes == 1
    assert_replayable(py.session.history)
    assert len([e for e in seen if e.type == "turn.failed"]) == 1
    assert await invoke(asynchronous, py, "call", "retry") == 42
    assert_replayable(py.session.history)
    await invoke(asynchronous, py, "close")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_python_errors_are_tool_observations_not_duplicated_user_cells(asynchronous):
    responses = Responses([tool("raise ValueError('python failed')"), completed()], [completed()])
    py = make_agent(asynchronous, responses)
    assert await invoke(asynchronous, py, "ask", "try") == ""
    assert "ValueError: python failed" in py.session.history[-1].output
    assert [item.type for item in py.session.history] == ["message", "custom_tool_call", "custom_tool_call_output"]
    await invoke(asynchronous, py, "close")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_compaction_and_callback_failure_do_not_append_orphan_tool_outputs(asynchronous, monkeypatch):
    monkeypatch.setattr(Context, "needs_compaction", lambda _, payload: any(
        item["type"] == "custom_tool_call_output" for item in payload["input"]
    ))
    measured = {"type": "response.completed", "response": {"usage": {"input_tokens": 90, "output_tokens": 5}}}
    responses = Responses([tool("x = 42", "prepare"), measured],
                          [tool("py.end_turn(x)", "finish"), completed()])
    py = make_agent(asynchronous, responses)

    def fail(_):
        raise RuntimeError("presentation failed")

    py.events.on("turn.completed", fail)
    with pytest.raises(RuntimeError, match="presentation failed"):
        await invoke(asynchronous, py, "call", "compute")
    assert [item.type for item in py.session.history] == [
        "compaction", "custom_tool_call", "custom_tool_call_output",
    ]
    assert_replayable(py.session.history)
    assert len(responses.compactions) == 1
    assert_replayable(responses.compactions[0]["input"])
    with pytest.raises(RuntimeError, match="No programmatic"):
        _ = py.call_params
    await invoke(asynchronous, py, "close")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_unknown_tool_and_native_extension_resolve_in_order(asynchronous):
    responses = Responses([tool("anything", "unknown", "missing"), tool("6", "extension", "double"), completed()], [completed()])
    py = make_agent(asynchronous, responses)
    py.agent.add_tool(CustomTool.from_function(lambda value: str(int(value) * 2), name="double"))
    await invoke(asynchronous, py, "ask", "work")
    outputs = [item.output for item in py.session.history if item.type == "custom_tool_call_output"]
    assert outputs == ["Unknown tool: 'missing'", "12"]
    assert_replayable(py.session.history)
    await invoke(asynchronous, py, "close")


@pytest.mark.asyncio
async def test_concurrent_turns_compaction_and_close_fail_without_touching_active_call():
    entered, release = asyncio.Event(), asyncio.Event()
    original = object()

    async def create(**params):
        async def stream():
            entered.set()
            await release.wait()
            yield tool("py.end_turn(py.call_params['data'])")
            yield completed()
        return stream()

    with Shell(silent=True) as shell:
        py = Agent(shell=shell, async_client=SimpleNamespace(responses=SimpleNamespace(create=create)))
        task = asyncio.create_task(py.acall("first", data=original))
        await entered.wait()
        for operation, args in ((py.aask, ("second",)), (py.acall, ("second",)),
                                (py.acompact, ()), (py.aclose, ())):
            with pytest.raises(RuntimeError, match="already executing"):
                await operation(*args)
        assert shell.namespace["py"] is py
        release.set()
        assert await task is original
        assert_replayable(py.session.history)
        await py.aclose()


def test_cross_thread_calls_are_rejected_without_deadlock():
    entered, release = threading.Event(), threading.Event()
    errors = []

    def create(**params):
        def stream():
            entered.set()
            assert release.wait(2)
            yield completed()
        return stream()

    with Agent(client=SimpleNamespace(responses=SimpleNamespace(create=create))) as py:
        def work():
            try:
                py.ask("first")
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=work)
        thread.start()
        try:
            assert entered.wait(2)
            with pytest.raises(RuntimeError, match="already executing"):
                py.ask("second")
        finally:
            release.set()
            thread.join(2)
        assert not thread.is_alive()
        assert not errors


@pytest.mark.asyncio
async def test_cancelled_response_repairs_all_pending_tool_calls_and_releases_session():
    entered = asyncio.Event()
    closed = []

    async def create(**params):
        async def stream():
            try:
                yield tool("should_not_run = True", "first")
                yield tool("should_not_run_run = True", "second")
                entered.set()
                await asyncio.Event().wait()
            finally:
                closed.append(True)
        return stream()

    with Shell(silent=True) as shell:
        py = Agent(shell=shell, async_client=SimpleNamespace(responses=SimpleNamespace(create=create)))
        task = asyncio.create_task(py.aask("cancel"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed == [True]
        assert_replayable(py.session.history)
        assert "should_not_run" not in shell.namespace
        await py.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_close_failure_is_retryable_and_does_not_leave_a_live_half_detached_agent(asynchronous, monkeypatch):
    closes = []

    def close():
        closes.append(True)
        if len(closes) == 1:
            raise RuntimeError("close failed")

    client = SimpleNamespace(close=close)
    monkeypatch.setattr("the_framework.agent.runtime.backend.AsyncOpenAI" if asynchronous else "the_framework.agent.runtime.backend.OpenAI", lambda: client)
    with Shell(silent=True) as shell:
        py = install(shell)
        assert (py.async_client if asynchronous else py.client) is client
        with pytest.raises(RuntimeError, match="close failed"):
            await invoke(asynchronous, py, "close")
        assert py.closed and not shell.closed
        assert "py" not in shell.namespace
        with pytest.raises(RuntimeError, match="closed"):
            await py.ask("must not restart")
        await invoke(asynchronous, py, "close")
        assert closes == [True, True]


def test_blocking_close_requires_async_cleanup_only_if_async_client_was_created():
    with Shell(silent=True) as shell:
        py = install(shell)
        client = py.async_client
        with pytest.raises(RuntimeError, match="aclose"):
            py.close()
        assert not py.closed and shell.namespace["py"] is py
        asyncio.run(py.aclose())
        assert client.is_closed()


@pytest.mark.parametrize("name", ["max_tool_rounds", "max_turn_depth", "max_cell_output"])
def test_invalid_limits_fail_before_attaching(name):
    with Shell(silent=True) as shell:
        with pytest.raises(ValueError, match="positive"):
            install(shell, **{name: 0})
        assert "py" not in shell.namespace and "py" not in shell.magics
        assert "post_run_hook" not in shell.hooks


def test_owned_shell_cannot_detach_from_inside_its_own_active_cell():
    py = make_agent(False, Responses())
    response = py.shell.run("py.close()", silent=True)
    assert isinstance(response.exception, RuntimeError)
    assert not py.closed and not py.shell.closed
    assert py.shell.namespace["py"] is py
    py.close()
    assert py.closed and py.shell.closed


def test_default_sync_client_is_native_lazy_and_closed_with_its_agent():
    from codex_backend_sdk import OpenAI
    with Agent() as py:
        client = py.client
        assert isinstance(client, OpenAI)
    assert client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_adaptive_names_drive_native_nested_calls_and_lifecycle(asynchronous):
    prefix = "await " if asynchronous else ""
    original = object()
    responses = Responses(
        [tool(f"part = {prefix}py('child', data=py.call_params['data'])\n"
              "py.end_turn(part)", "parent"), completed()],
        [tool("py.end_turn(py.call_params['data'])", "child"), completed()],
        [{"type": "response.output_text.delta", "item_id": "message-1", "delta": "hello"}, completed()],
        [completed()],
    )
    py = make_agent(asynchronous, responses)
    assert await invoke(asynchronous, py, "call", "parent", data=original) is original
    assert await invoke(asynchronous, py, "ask", "hello") == "hello"
    assert await invoke(asynchronous, py, "generate") == ""
    assert await invoke(asynchronous, py, "run_python_code", "value = 42\nvalue") == "42\n"
    await invoke(asynchronous, py, "compact")
    assert len(responses.compactions) == 1
    assert_replayable(responses.requests[2]["input"])
    await invoke(asynchronous, py, "close")
    assert py.closed


@pytest.mark.asyncio
async def test_sync_magic_inside_async_host_keeps_native_sync_execution():
    responses = Responses([{"type": "response.output_text.delta", "item_id": "message-1", "delta": "hello"}, completed()])
    with Shell(silent=True) as shell:
        py = make_agent(False, responses, shell=shell)
        response = shell.run("%py hello", silent=True)
        assert response.exception is None
        assert '"mode":"synchronous"' in responses.requests[0]["input"][-1]["content"][0]["text"]
        await py.close()


@pytest.mark.asyncio
async def test_blocking_cell_inside_async_host_uses_native_sync_py_api():
    if not hasattr(Shell, "active_run_context"):
        pytest.skip("requires Pynteract's task-owned cell context")
    sync = Responses([tool("py.end_turn(('blocking', py.call_params['data']))", "sync"),
                      completed()])
    async_ = Responses([tool("py.end_turn(('async', py.call_params['data']))", "async"),
                        completed()])
    original = object()
    with Shell(namespace={"original": original}, silent=True) as shell:
        async with Agent(shell=shell, client=sync.client(False), async_client=async_.client(True)) as py:
            response = shell.run("py('sync cell', data=original)")
            assert response.exception is None and response.result == ("blocking", original)
            response = await shell.arun("await py('async cell', data=original)")
            assert response.exception is None and response.result == ("async", original)
            assert len(sync.requests) == len(async_.requests) == 1
            assert shell.active_run_context is None


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_end_turn_skips_other_tools_and_does_not_compact(asynchronous):
    measured = {"type": "response.completed", "response": {"usage": {"input_tokens": 99}}}
    responses = Responses([tool("py.end_turn(py.call_params['obj'])", "return"),
                           tool("py.call_params['obj'].append('wrong')", "later"), measured])
    py = make_agent(asynchronous, responses)
    obj = []
    assert await invoke(asynchronous, py, "call", "finish now", obj=obj) is obj
    assert obj == [] and len(responses.requests) == 1 and not responses.compactions
    assert_replayable(py.session.history)
    assert [r.call_id for r in py.session.history if r.type == "custom_tool_call_output"] == ["return", "later"]
    assert "not executed" in py.session.history[-1].output
    await invoke(asynchronous, py, "close")
