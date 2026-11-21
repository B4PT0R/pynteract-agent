"""Select a native workflow driver from the caller context."""
from __future__ import annotations

import asyncio

from the_framework.utils.workflow import arun, run

__all__ = ["arun", "in_async_context", "run"]


def in_async_context():
    """Whether the caller can await native asynchronous operations."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
