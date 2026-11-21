"""The host owns operation lifetime without changing Shell or Py semantics."""
import asyncio
from types import SimpleNamespace

import pytest
from pynteract import Shell

from pynteract_agent import LocalHost, install


@pytest.mark.asyncio
async def test_cancel_agent_only_wait_then_reuse_workspace():
    entered, closed = asyncio.Event(), asyncio.Event()
    requests = []

    async def create(**params):
        requests.append(params)

        async def stream():
            try:
                if len(requests) == 1:
                    entered.set()
                    await asyncio.Event().wait()
                else:
                    yield {"type": "response.output_item.done", "item": {
                        "type": "custom_tool_call", "name": "run_python_code",
                        "call_id": "result", "input": "py.end_turn(py.call_params['data'])",
                    }}
                    yield {"type": "response.completed", "response": {}}
            finally:
                closed.set()

        return stream()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with Shell(silent=True) as shell:
        async with install(shell, async_client=client) as py:
            host = LocalHost(py)
            try:
                shell.run("old_state = 7")
                operation = host.submit_ask("wait for the model")
                assert operation.status == "pending" and host.active is operation
                await asyncio.wait_for(entered.wait(), 2)
                assert operation.status == "running"
                assert not shell.interrupt()  # Agent-only wait: no active Shell cell.
                with pytest.raises(RuntimeError, match="already running"):
                    host.submit_cell("pass")

                assert operation.cancel()
                assert operation.status == "cancelling" and not operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(operation.wait(), 2)
                assert closed.is_set() and operation.status == "cancelled"
                assert not operation.cancel() and host.active is None

                cell = host.submit_cell("old_state + 1", filename="inspection")
                assert (await cell.wait()).result == 8
                assert cell.status == "completed" and cell.id > operation.id
                native = object()
                call = host.submit_call("return the object", data=native)
                assert await call.wait() is native
            finally:
                active = host.active
                if active is not None:
                    active.cancel()
                    try:
                        await active.wait()
                    except asyncio.CancelledError:
                        pass


@pytest.mark.asyncio
async def test_cancel_cell_drains_finally_and_keeps_native_state():
    with Shell(silent=True) as shell:
        started, exited = asyncio.Event(), asyncio.Event()
        shell.update_namespace(started=started, exited=exited, gate=asyncio.Event())
        async with install(shell) as py:
            host = LocalHost(py)
            cell = host.submit_cell(
                "state = ['before']\n"
                "try:\n"
                "    started.set()\n"
                "    await gate.wait()\n"
                "finally:\n"
                "    state.append('cleanup')\n"
                "    exited.set()"
            )
            try:
                await asyncio.wait_for(started.wait(), 2)
            finally:
                cell.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(cell.wait(), 2)
            assert exited.is_set() and cell.status == "cancelled"
            assert (await host.submit_cell("state").wait()).result == ["before", "cleanup"]


@pytest.mark.asyncio
async def test_wait_is_observational_and_cancelling_pending_prevents_execution():
    with Shell(silent=True) as shell:
        gate = asyncio.Event()
        shell.update_namespace(gate=gate)
        async with install(shell) as py:
            host = LocalHost(py)
            pending = host.submit_cell("should_not_run = True")
            assert pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending.wait()
            assert pending.status == "cancelled" and "should_not_run" not in shell.namespace

            running = host.submit_cell("await gate.wait()\n42")
            try:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(running.wait(), 0.01)
                assert host.active is running and not running.done
            finally:
                gate.set()
            assert (await running.wait()).result == 42
            assert running.status == "completed"


@pytest.mark.asyncio
async def test_cell_errors_stay_in_response_and_backend_errors_raise():
    async def create(**_):
        raise ValueError("backend rejected the turn")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with Shell(silent=True) as shell:
        async with install(shell, async_client=client) as py:
            host = LocalHost(py)
            cell = host.submit_cell("raise LookupError('cell error')")
            assert isinstance((await cell.wait()).exception, LookupError)
            assert cell.status == "failed"
            ask = host.submit_ask("raise from the backend")
            with pytest.raises(ValueError, match="backend rejected"):
                await ask.wait()
            assert ask.status == "failed" and host.active is None


@pytest.mark.asyncio
async def test_cell_hooks_can_see_the_submitted_handle_before_first_event():
    with Shell(silent=True) as shell:
        async with install(shell) as py:
            host = LocalHost(py)
            seen = []
            shell.hooks["input_hook"] = lambda _: seen.append(host.active)
            loop = asyncio.get_running_loop()
            previous = loop.get_task_factory()
            if hasattr(asyncio, "eager_task_factory"):
                loop.set_task_factory(asyncio.eager_task_factory)
            try:
                cell = host.submit_cell("42")
                assert (await cell.wait()).result == 42
            finally:
                loop.set_task_factory(previous)
            assert seen == [cell]
