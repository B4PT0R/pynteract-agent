"""The default suite must never authenticate or contact an external backend."""
import os

import httpx
import pytest
from codex_backend_sdk import AsyncOpenAI, OpenAI


@pytest.fixture(autouse=True)
def offline_by_default(monkeypatch, request):
    if request.node.get_closest_marker("live") and os.environ.get("PY_AGENT_LIVE_TESTS") == "1":
        return

    def blocked(*args, **kwargs):
        raise AssertionError("Network/authentication is forbidden in offline Py tests; inject a fake client")

    monkeypatch.setattr(OpenAI, "authenticate", blocked)
    monkeypatch.setattr(AsyncOpenAI, "authenticate", blocked)
    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(httpx.AsyncClient, "send", blocked)
