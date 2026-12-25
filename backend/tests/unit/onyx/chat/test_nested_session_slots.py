"""A chat turn holds one DB connection while it opens a second, in its
preparation and when it builds its tools. A burst of turns must wait there, or
the turns take the whole pool and block each other until the pool timeout."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from onyx.chat import process_message
from onyx.configs.app_configs import (
    POSTGRES_API_SERVER_POOL_OVERFLOW,
    POSTGRES_API_SERVER_POOL_SIZE,
)
from onyx.db.engine import sql_engine
from onyx.server.query_and_chat.models import SendMessageRequest
from onyx.tools import tool_constructor

_POOL = POSTGRES_API_SERVER_POOL_SIZE + POSTGRES_API_SERVER_POOL_OVERFLOW


class _Opened(Exception):
    """The work got to its first DB session."""


def _prepare(opens: MagicMock) -> None:
    with (
        patch.object(process_message, "get_session_with_current_tenant", opens),
        patch.object(process_message, "get_cache_backend"),
    ):
        process_message.prepare_chat_turn(
            SendMessageRequest(message="hello"), MagicMock(), None
        )


def _build_tools(opens: MagicMock) -> None:
    with patch.object(
        tool_constructor, "get_session_with_current_tenant_if_none", opens
    ):
        tool_constructor.construct_tools(
            configuration=MagicMock(),
            user=MagicMock(),
            llm=MagicMock(),
            enable_memory_tool=False,
            read_memories=False,
        )


@contextmanager
def _hold_every_slot() -> Iterator[Callable[[], None]]:
    """Takes all slots. Yields what gives one back."""
    held = 0
    while sql_engine._nested_session_slots.acquire(blocking=False):
        held += 1
    # Two connections for each holder fit in the pool.
    assert 0 < held * 2 <= _POOL

    def give_back() -> None:
        nonlocal held
        held -= 1
        sql_engine._nested_session_slots.release()

    try:
        yield give_back
    finally:
        while held:
            give_back()


@pytest.mark.parametrize("work", [_prepare, _build_tools])
def test_a_turn_waits_for_a_slot_before_its_first_connection(
    work: Callable[[MagicMock], None],
) -> None:
    opened = threading.Event()

    def open_session(*_args: object, **_kwargs: object) -> None:
        opened.set()
        raise _Opened

    def run() -> None:
        with pytest.raises(_Opened):
            work(MagicMock(side_effect=open_session))

    with _hold_every_slot() as give_back:
        turn = threading.Thread(target=run)
        turn.start()
        assert not opened.wait(0.3)
        give_back()
        assert opened.wait(10)
        turn.join(10)
        # A turn that fails gives its slot back.
        assert sql_engine._nested_session_slots.acquire(timeout=10)
        sql_engine._nested_session_slots.release()
