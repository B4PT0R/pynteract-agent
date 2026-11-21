from types import SimpleNamespace

import pytest

from pynteract_agent import Py


class Responses:
    def __init__(self):
        self.inputs = []
        self.compactions = []
        self.fail = False
        self.code = None

    async def create(self, **kwargs):
        self.inputs.append(kwargs["input"])

        async def events():
            if self.code is not None:
                code, self.code = self.code, None
                yield {"type": "response.output_item.done", "item": {
                    "type": "custom_tool_call", "name": "run_python_code",
                    "call_id": "c1", "input": code,
                }}
            yield {"type": "response.completed", "response": {"usage": {
                "input_tokens": 90, "output_tokens": 5, "total_tokens": 95,
                "input_tokens_details": {"cached_tokens": 80},
            }}}

        return events()

    async def compact(self, **kwargs):
        self.compactions.append(kwargs["input"])
        if self.fail:
            raise RuntimeError("compaction unavailable")
        return {"id": "compaction-1", "output": [
            {"type": "compaction", "encrypted_content": "opaque"},
        ], "usage": {"input_tokens": 500, "output_tokens": 20}}


def make_py(responses):
    return Py(async_client=SimpleNamespace(responses=responses))


@pytest.mark.asyncio
async def test_framework_compacts_shell_observations_without_losing_objects_or_live_context():
    responses = Responses()
    async with make_py(responses) as py:
        await py.ask("baseline")
        py.agent.configs.compaction.context_token_limit = py.agent.context.last_local_input_tokens + 1000
        await py.shell.arun("preserved = object(); print('é' * 4000)", silent=True)
        original = py.shell.namespace["preserved"]
        await py.ask("continue")

        [compacted] = responses.compactions
        assert any("é" * 4000 in str(item) for item in compacted)
        assert all("execution_context" not in str(item) for item in compacted)
        assert responses.inputs[-1][0]["encrypted_content"] == "opaque"
        assert '"active_task":"continue"' in responses.inputs[-1][-1]["content"][0]["text"]
        assert py.shell.namespace["preserved"] is original
        assert py.session.context_usage.total_tokens == 95
        assert py.session.context_usage.input_tokens_details.cached_tokens == 80


@pytest.mark.asyncio
async def test_failed_automatic_compaction_keeps_canonical_prompt_and_fails_turn():
    responses = Responses()
    responses.fail = True
    async with make_py(responses) as py:
        py.agent.configs.compaction.context_token_limit = 1
        seen = []
        py.events.on("turn.failed", seen.append)
        with pytest.raises(RuntimeError, match="compaction unavailable"):
            await py.ask("keep this")
        assert py.session.history[-1].content[0].text == "keep this"
        assert seen and "compaction unavailable" in seen[0].error
        assert not responses.inputs


@pytest.mark.asyncio
async def test_compaction_preserves_notifications_added_during_request():
    responses = Responses()
    async with make_py(responses) as py:
        original = responses.compact

        async def compact(**kwargs):
            py.notify("arrived while compacting")
            return await original(**kwargs)

        responses.compact = compact
        assert (await py.compact()).id == "compaction-1"
        assert py.session.history[-1].content[0].text == "arrived while compacting"


@pytest.mark.asyncio
async def test_automatic_compaction_includes_completed_tool_pair():
    responses = Responses()
    async with make_py(responses) as py:
        await py.ask("baseline")
        py.agent.configs.compaction.context_token_limit = py.agent.context.last_local_input_tokens + 1000
        responses.code = "tool_value = 42\nprint('é' * 4000)"
        await py.ask("compute")
        [compacted] = responses.compactions
        assert compacted[-2]["type"] == "custom_tool_call"
        assert compacted[-1]["type"] == "custom_tool_call_output"
        assert compacted[-1]["call_id"] == compacted[-2]["call_id"]
        assert py.shell.namespace["tool_value"] == 42
