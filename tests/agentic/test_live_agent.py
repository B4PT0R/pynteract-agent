"""Opt-in end-to-end checks against the authenticated Codex backend."""

import asyncio
import os

import pytest

from pynteract_agent import Agent

pytestmark = [
    pytest.mark.agentic,
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("PY_AGENT_LIVE_TESTS") != "1",
        reason="set PY_AGENT_LIVE_TESTS=1 to use the authenticated Codex backend",
    ),
]


def test_live_model_uses_the_shared_python_session():
    async def scenario():
        agent = Agent()
        try:
            response = await agent.shell.arun(
                "%py Use run_python_code to set live_test_value to 20 + 22 in our "
                "shared session, inspect its value, then tell me the result briefly.",
                silent=True,
            )
            return agent, response
        finally:
            await agent.aclose()

    agent, response = asyncio.run(scenario())

    assert response.exception is None
    assert agent.shell.namespace["live_test_value"] == 42
    assert "42" in response.stdout
    assert any(item.type == "custom_tool_call" for item in agent.session.history)
