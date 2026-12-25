"""Slots for work that opens a second DB session while it holds one.

A burst of such work can take every connection of a pool, and then each holder
waits for another until the pool timeout. Each engine has its own slots, half
as many as its pool has connections: every holder can get its second
connection, and a busy database does not delay the tenants of another one.
"""

import threading
import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy.engine import Engine

_CHECK_INTERVAL_S = 0.25

_slots: weakref.WeakKeyDictionary[Engine, threading.BoundedSemaphore] = (
    weakref.WeakKeyDictionary()
)


def add_session_slots(engine: Engine, engine_kwargs: dict[str, Any]) -> None:
    """Give a new engine the slots for the pool in its `create_engine` arguments.
    An engine without a pool opens connections without a limit and gets none."""
    pool_size = engine_kwargs.get("pool_size")
    if pool_size is not None:
        connections = pool_size + engine_kwargs.get("max_overflow", 0)
        _slots[engine] = threading.BoundedSemaphore(max(1, connections // 2))


@contextmanager
def session_slot(
    engine: Engine, check: Callable[[], None] | None = None
) -> Generator[None, None, None]:
    """Hold one of the engine's slots. `check` raises to end the wait."""
    slots = _slots.get(engine)
    if slots is None:
        yield
        return
    if check is None:
        slots.acquire()
    else:
        while not slots.acquire(timeout=_CHECK_INTERVAL_S):
            check()
    try:
        if check is not None:
            check()
        yield
    finally:
        slots.release()
