"""Py can join an existing session without taking ownership of its host."""
import asyncio
from types import SimpleNamespace

import pytest
from pynteract import Shell

from pynteract_agent import Agent, install


class Responses:
    def __init__(self, code="data.append(42)"):
        self.code = code
        self.calls = []

    async def create(self, **params):
        self.calls.append(params)

        async def stream():
            if params["input"][-2]["type"] == "message":
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "name": "run_python_code",
                    "call_id": "change-data", "input": self.code,
                }}
            yield {"type": "response.completed", "response": {}}

        return stream()


def fake_client():
    return SimpleNamespace(responses=Responses())


@pytest.mark.asyncio
async def test_install_from_existing_cell_and_use_both_magics_and_python_calls():
    seen = []

    def post_run(response):
        seen.append(response.input)
        return response

    data = []
    client = fake_client()
    with Shell(silent=True, post_run_hook=post_run) as shell:
        shell.update_namespace(data=data, client=client)
        shell.run("before_install = 7\nprint(before_install)")
        old_history = list(shell.history.items())
        response = shell.run(
            "from pynteract_agent import install\n"
            "py = install(__shell__, async_client=client)"
        )
        assert response.exception is None
        py = shell.namespace["py"]
        assert py.shell is shell
        assert shell.namespace["data"] is data
        assert list(shell.history.items())[:1] == old_history
        assert "before_install = 7" in py.session.history[0].content[0].text
        assert "7\n" in py.session.history[0].content[0].text
        assert client.responses.calls == []
        assert len(py.session.history) == 2

        for code in ("%py change data", "%%py\nchange data again", 'await py.aask("once more")'):
            response = await shell.arun(code)
            assert response.exception is None
        assert data == [42, 42, 42]
        assert seen.count("data.append(42)") == 3
        assert all(len(call["input"]) for call in client.responses.calls)
        # Tool execution is replayed as tool output, not duplicated as user cells.
        assert not any("data.append(42)" in item.content[0].text
                       for item in py.session.history if item.type == "message")
        await shell.arun("await py.aclose()")
        assert not shell.closed
        assert shell.hooks["post_run_hook"] is post_run
        assert "py" not in shell.magics
        assert "py" not in shell.namespace and "agent" not in shell.namespace
        assert shell.run("data.append(99)").exception is None
        assert data[-1] == 99


@pytest.mark.asyncio
async def test_install_is_idempotent_and_reinstall_after_close_is_fresh():
    with Shell(silent=True) as shell:
        py = install(shell, async_client=fake_client())
        hooks = dict(shell.hooks)
        assert install(shell) is py
        assert shell.hooks == hooks
        with pytest.raises(ValueError, match="already installed"):
            install(shell, model="another-model")
        shell.run("x = 42")
        assert len(py.session.history) == 1
        await py.aclose()
        await py.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await py.aask("hello")
        new_py = install(shell, async_client=fake_client())
        assert new_py is not py
        assert len(new_py.session.history) == 1
        await new_py.aclose()


@pytest.mark.parametrize("occupied", ["py", "%py"])
def test_install_refuses_collisions_without_mutating_host(occupied):
    with Shell(silent=True) as shell:
        original = object()
        if occupied == "%py":
            shell.register_magic(lambda text: original, name="py")
        else:
            shell.update_namespace(**{occupied: original})
        namespace, hooks, magics = dict(shell.namespace), dict(shell.hooks), dict(shell.magics)
        with pytest.raises(ValueError, match="overwrite"):
            install(shell, async_client=fake_client())
        assert shell.namespace == namespace
        assert shell.hooks == hooks
        assert shell.magics == magics


def test_install_refuses_closed_shell():
    shell = Shell()
    shell.close()
    with pytest.raises(RuntimeError, match="closed Shell"):
        install(shell, async_client=fake_client())


@pytest.mark.asyncio
async def test_close_preserves_host_replacements_and_injected_client():
    with Shell(silent=True) as shell:
        closed = []
        client = fake_client()
        client.close = lambda: closed.append(True)
        py = install(shell, async_client=client)
        seen = []

        def wrapper(response):
            seen.append(response.input)
            return response

        shell.hooks["post_run_hook"] = wrapper
        shell.update_namespace(py="host", agent="host")
        shell.register_magic(str.upper, name="py")
        magic = shell.magics["py"]
        await py.aclose()
        assert shell.hooks["post_run_hook"] is wrapper
        assert shell.namespace["py"] == shell.namespace["agent"] == "host"
        assert shell.magics["py"] is magic
        assert not closed
        shell.run("x = 1")
        assert seen == ["x = 1"]
        assert py.session.history == []


@pytest.mark.asyncio
async def test_install_is_lazy_and_closes_owned_client_only(monkeypatch):
    closed = []
    client = fake_client()
    client.close = lambda: closed.append(True)
    monkeypatch.setattr("the_framework.agent.runtime.backend.AsyncOpenAI", lambda: client)
    with Shell(silent=True) as shell:
        py = install(shell)
        assert not client.responses.calls
        assert py.async_client is client
        await py.aclose()
        await py.aclose()
        assert closed == [True]
        assert not shell.closed


@pytest.mark.asyncio
async def test_attached_programmatic_call_returns_native_object():
    data = object()
    client = SimpleNamespace(responses=Responses(
        "py.end_turn(py.call_params['data'])"
    ))
    with Shell(silent=True) as shell:
        shell.update_namespace(client=client, data=data)
        response = await shell.arun(
            "from pynteract_agent import install\n"
            "py = install(__shell__, async_client=client)\n"
            "result = await py.acall('return the original', data=data)"
        )
        assert response.exception is None
        assert shell.namespace["result"] is data
        await shell.namespace["py"].aclose()


@pytest.mark.asyncio
async def test_attach_midway_through_native_pynteract_repl(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    cells = iter([
        "data = []",
        "from pynteract_agent import install; py = install(__shell__, async_client=client)",
        "%py update our existing data",
        "await py.aclose()",
        "data.append(99)",
        "exit()",
    ])

    async def prompt(*args, **kwargs):
        return next(cells)

    monkeypatch.setattr("pynteract.shell.prompt_async", prompt)
    with Shell(silent=True) as shell:
        shell.update_namespace(client=fake_client())
        assert await shell.ainteract() == 0
        assert shell.namespace["data"] == [42, 99]
        assert not shell.closed
        assert "py" not in shell.namespace


@pytest.mark.asyncio
async def test_install_preserves_worker_proxy_and_shares_native_objects():
    proxy = SimpleNamespace(tools=object())
    data = []
    with Shell(namespace={"agent": proxy, "data": data}, silent=True) as shell:
        py = install(shell, async_client=fake_client())
        assert shell.namespace["agent"] is proxy
        assert shell.namespace["py"] is py
        assert install(shell) is py
        direct = await shell.arun("data.append(7)")
        turn = await shell.arun("%py update data")
        assert direct.exception is turn.exception is None
        assert data == [7, 42]
        assert shell.namespace["agent"] is proxy
        await py.aclose()
        assert shell.namespace["agent"] is proxy
        assert "py" not in shell.namespace
        assert not shell.closed


@pytest.mark.asyncio
async def test_close_only_detaches_names_installed_by_py():
    with Shell(namespace={"agent": object()}, silent=True) as shell:
        py = install(shell, async_client=fake_client())
        # A host-created alias is not owned by Py, even when it points to Py.
        shell.namespace["agent"] = py
        await py.aclose()
        assert shell.namespace["agent"] is py


@pytest.mark.asyncio
async def test_host_observes_both_origins_and_reinstall_does_not_replay_tools():
    host = []
    with Shell(silent=True) as shell:
        subscribe = getattr(shell, "observe_cells", None)
        if subscribe is None:
            pytest.skip("requires the Pynteract cell observer API")
        unsubscribe = subscribe(host.append)
        proxy = object()
        shell.update_namespace(agent=proxy, data=[])
        py = install(shell, async_client=SimpleNamespace(responses=Responses(
            "__shell__.run('data.append(42)')"
        )))
        from_user = []
        py.events.on("shell.cell.completed", from_user.append)
        await shell.arun("%py update data")
        assert shell.namespace["data"] == [42]
        assert [response.context.origin for response in host] == ["py.tool", "py.tool", "user"]
        assert not from_user

        observed = await shell.arun("data.append(7)", filename="user-cell")
        assert from_user[0].cell_name == observed.context.name == "user-cell"
        assert from_user[0].origin == "user"
        assert shell.namespace["agent"] is proxy
        await py.aclose()
        replacement = install(shell)
        messages = [item.content[0].text for item in replacement.session.history]
        assert len(messages) == 1 and "data.append(7)" in messages[0]
        await replacement.aclose()
        shell.run("data.append(8)")
        assert len(host) == 5
        unsubscribe()


def test_install_rejects_an_old_shell_without_partial_attachment(monkeypatch):
    monkeypatch.delattr(Shell, "cell")
    with Shell(silent=True) as shell:
        with pytest.raises(RuntimeError, match="requires Pynteract"):
            install(shell)
        assert "py" not in shell.namespace and "py" not in shell.magics


@pytest.mark.asyncio
async def test_restart_keeps_the_agent_and_magics_but_starts_a_new_context(monkeypatch, tmp_path):
    monkeypatch.setenv("PYNTERACT_CONFIG_DIR", str(tmp_path))
    (tmp_path / "startup.py").write_text(
        "from pynteract_agent import install\n"
        "assert install(__shell__) is py\n"
        "data = []\n"
        "await __import__('asyncio').sleep(0)\n"
    )
    with Shell(silent=True) as shell:
        if not hasattr(shell, "guard_namespace_reset"):
            pytest.skip("requires the Pynteract reset guard API")
        client = fake_client()
        async with install(shell, async_client=client) as py:
            initial_magic = shell.magics["py"]
            shell.run("old_marker = 42")
            initial_session = py.session
            config = py.config
            initial_agent = py.agent
            py.session.anchor_token_count = 42
            assert len(initial_session.history) == 1

            # Reset from a cell, with async startup on the same Shell.
            response = await shell.arun(
                "old_reset_marker = True\n"
                "assert await __shell__.arestart_session(announce=False) == 0"
            )
            assert response.exception is None
            assert shell.namespace["py"] is py and install(shell) is py
            assert shell.magics["py"] is not initial_magic
            assert py.config is config and py.agent is not initial_agent
            assert py.async_client is client and not client.responses.calls
            assert py.session.id != initial_session.id
            assert py.session.anchor_token_count is None
            assert len(initial_session.history) == len(py.session.history) == 1
            assert "startup" not in shell.namespace
            assert "data = []" in py.session.history[0].content[0].text
            assert "old_marker" not in shell.namespace and "old_reset_marker" not in shell.namespace
            assert any("old_marker" in item.input for item in shell.history.values())

            assert (await shell.arun("%py after restart")).exception is None
            assert shell.namespace["data"] == [42]
            assert not any("old_marker" in str(call["input"]) for call in client.responses.calls)
            assert not any("old_reset_marker" in str(call["input"]) for call in client.responses.calls)

        # Retained Shell history is still split by generation after reattaching.
        with install(shell) as replacement:
            assert len(replacement.session.history) == 1
            assert "data = []" in replacement.session.history[0].content[0].text
        shell.reset_namespace()
        assert "py" not in shell.namespace and "py" not in shell.magics


@pytest.mark.asyncio
async def test_reset_rejected_while_model_is_awaiting_io_without_a_shell_cell():
    started, unblock = asyncio.Event(), asyncio.Event()

    class WaitingResponses:
        async def create(self, **params):
            started.set()
            await unblock.wait()

            async def stream():
                yield {"type": "response.completed", "response": {}}

            return stream()

    with Shell(silent=True) as shell:
        if not hasattr(shell, "guard_namespace_reset"):
            pytest.skip("requires the Pynteract reset guard API")
        client = SimpleNamespace(responses=WaitingResponses())
        async with install(shell, async_client=client) as py:
            shell.run("keep_until_reset = 1")
            running = asyncio.create_task(py.ask("wait"))
            try:
                await asyncio.wait_for(started.wait(), 2)
                with pytest.raises(RuntimeError, match="already executing"):
                    shell.reset_namespace()
                if hasattr(shell, "guard_namespace_replacement"):
                    candidate = {"value": 123}
                    with pytest.raises(RuntimeError, match="already executing"):
                        shell.set_namespace(candidate)
                    assert candidate == {"value": 123}
                assert shell.namespace_generation == 0
                assert shell.namespace["keep_until_reset"] == 1
                assert shell.namespace["py"] is py
            finally:
                unblock.set()
                await asyncio.wait_for(running, 2)
            shell.reset_namespace()
            assert shell.namespace_generation == 1
            assert shell.namespace["py"] is py and "py" in shell.magics
            assert not py.session.history


@pytest.mark.parametrize("already_bound", [False, True])
def test_replace_namespace_keeps_py_and_magic_but_starts_fresh(already_bound):
    with Shell(silent=True) as shell:
        if not hasattr(shell, "guard_namespace_replacement"):
            pytest.skip("requires namespace replacement guards")
        with install(shell) as py:
            shell.run("old_marker = True")
            original = shell.namespace
            previous = py.session
            magic = shell.magics["py"]
            proxy = object()
            candidate = {"agent": proxy}
            if already_bound:
                candidate["py"] = py

            assert shell.set_namespace(candidate) is candidate
            assert shell.namespace is candidate and candidate["py"] is py
            assert candidate["agent"] is proxy and shell.magics["py"] is magic
            assert install(shell) is py and "py" not in original
            assert original["old_marker"] is True
            assert shell.namespace_generation == 1
            assert py.session.id != previous.id and py.session.history == []
            fresh = py.session
            assert shell.set_namespace(candidate) is candidate
            assert py.session is fresh and shell.namespace_generation == 1
            shell.run("new_marker = 42")

        assert candidate["agent"] is proxy and "py" not in candidate
        with install(shell) as reattached:
            assert len(reattached.session.history) == 1
            assert "new_marker" in reattached.session.history[0].content[0].text


def test_replace_namespace_never_overwrites_the_hosts_py():
    with Shell(silent=True) as shell:
        if not hasattr(shell, "guard_namespace_replacement"):
            pytest.skip("requires namespace replacement guards")
        with install(shell) as py:
            sentinel = object()
            candidate = {"py": sentinel}
            original = shell.namespace
            magic = shell.magics["py"]
            session = py.session
            with pytest.raises(ValueError, match="would overwrite: py"):
                shell.set_namespace(candidate)
            assert shell.namespace is original and original["py"] is py
            assert shell.magics["py"] is magic and py.session is session
            assert shell.namespace_generation == 0 and candidate == {"py": sentinel}


def test_cell_that_swaps_namespace_stays_out_of_the_new_model_history():
    with Shell(silent=True) as shell:
        if not hasattr(shell, "guard_namespace_replacement"):
            pytest.skip("requires namespace replacement guards")
        with install(shell) as py:
            candidate = {"fresh": 42}
            shell.update_namespace(candidate=candidate)
            response = shell.run("__shell__.set_namespace(candidate); 7", filename="swap")
            assert response.exception is None and response.result == 7
            assert shell.history["swap"] is response
            assert response.context.namespace_generation == 0
            assert shell.namespace_generation == 1 and shell.namespace is candidate
            assert candidate["py"] is py and "py" in shell.magics
            assert not py.session.history
            assert shell.run("fresh").result == 42
            assert len(py.session.history) == 1
            assert "fresh" in py.session.history[0].content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("include_history, observe_live", [(False, True), (True, False)])
async def test_cell_context_controls_are_independent(include_history, observe_live):
    client = SimpleNamespace(responses=Responses(code="pass"))
    with Shell(silent=True) as shell:
        shell.run("old_marker = 'old output'\nprint(old_marker)")
        agent = install(shell, async_client=client,
                        include_shell_history=include_history, observe_shell_cells=observe_live)
        seen = []
        agent.events.on("shell.cell.completed", seen.append)
        shell.run("new_marker = 'new output'\nprint(new_marker)")
        await agent.aask("inspect context")

        prompt = str(client.responses.calls[0]["input"])
        assert ("old_marker" in prompt and "old output" in prompt) is include_history
        assert ("new_marker" in prompt and "new output" in prompt) is observe_live
        assert len(seen) == int(observe_live)
        assert shell.namespace["old_marker"] == "old output"
        assert shell.namespace["new_marker"] == "new output"

        if not observe_live:
            agent.config.observe_shell_cells = True
            shell.run("later_marker = 42")
            assert len(seen) == 1 and seen[0].code == "later_marker = 42"
            assert "new_marker" not in str(agent.session.history)


@pytest.mark.parametrize("operation", ["reset", "replace"])
def test_failed_agent_rebuild_preserves_namespace_and_session(operation):
    from the_framework.agent import AgentSpec

    fail = False

    def initialize(agent):
        if fail:
            raise ValueError("recipe failed")

    with Shell(silent=True) as shell, install(shell, spec=AgentSpec(name="py", initializers=(initialize,))) as py:
        shell.run("marker = 42")
        old_namespace, old_session, old_magic = shell.namespace, py.session, shell.magics["py"]
        generation = shell.namespace_generation
        candidate = {"new_marker": 17}
        change = shell.reset_namespace if operation == "reset" else lambda: shell.set_namespace(candidate)

        fail = True
        with pytest.raises(ValueError, match="recipe failed"):
            change()
        assert shell.namespace is old_namespace and old_namespace["marker"] == 42
        assert shell.namespace_generation == generation
        assert shell.magics["py"] is old_magic and py.session is old_session
        assert install(shell) is py and "py" not in candidate

        fail = False
        change()
        assert shell.namespace_generation == generation + 1
        assert py.session is not old_session and install(shell) is py
