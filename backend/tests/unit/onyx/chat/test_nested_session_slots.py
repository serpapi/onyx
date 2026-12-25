"""A chat turn holds one DB connection while it opens a second, in its
preparation and when it builds its tools. A burst of turns must wait there, or
the turns take the whole pool and block each other until the pool timeout."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.engine import Engine

from onyx.chat import process_message
from onyx.db.engine import session_slots, shard_registry, sql_engine
from onyx.db.engine.shard_registry import ShardRegistry, ShardSpec
from onyx.db.engine.sql_engine import SqlEngine, nested_session_slot
from onyx.llm.cancellation import (
    AgentCancelled,
    CancellationSignal,
    cancellation_scope,
)
from onyx.server.query_and_chat.models import SendMessageRequest
from onyx.tools import tool_constructor
from shared_configs.contextvars import CURRENT_TENANT_ID_CONTEXTVAR

_SHARD_B = ShardSpec(
    name="b", host="localhost", port="1", db="b", user="u", password="p"
)


class _Opened(Exception):
    """The work got to its first DB session."""


@pytest.fixture
def engines() -> Iterator[dict[str, Engine]]:
    """The default engine with the pool of the Slack listener, and a shard
    engine with a smaller pool. Neither connects. The tenant's name is its
    shard."""
    # Fail, not reuse, when another test left an engine.
    assert SqlEngine._engine is None
    with (
        patch.object(shard_registry, "ONYX_DB_SHARD_POOL_SIZE", 4),
        patch.object(shard_registry, "ONYX_DB_SHARD_POOL_OVERFLOW", 2),
        patch.object(shard_registry, "get_shard_specs", return_value={"b": _SHARD_B}),
        SqlEngine.scoped_engine(
            pool_size=20,
            max_overflow=5,
            connection_string="postgresql+psycopg2://u:p@localhost:1/a",
        ),
    ):
        built = {"a": SqlEngine.get_engine(), "b": ShardRegistry.get_engine("b")}
        with patch.object(sql_engine, "get_engine_for_tenant", built.__getitem__):
            yield built


@contextmanager
def _as_tenant(tenant: str) -> Iterator[None]:
    token = CURRENT_TENANT_ID_CONTEXTVAR.set(tenant)
    try:
        yield
    finally:
        CURRENT_TENANT_ID_CONTEXTVAR.reset(token)


@contextmanager
def _hold_every_slot(engine: Engine) -> Iterator[Callable[[], None]]:
    """Takes all slots of the engine. Yields what gives one back."""
    slots = session_slots._slots[engine]
    held = 0
    while slots.acquire(blocking=False):
        held += 1

    def give_back() -> None:
        nonlocal held
        held -= 1
        slots.release()

    try:
        yield give_back
    finally:
        while held:
            give_back()


def _free_slots(engine: Engine) -> int:
    return session_slots._slots[engine]._value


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


def test_each_engine_has_half_of_its_own_pool_as_slots(
    engines: dict[str, Engine],
) -> None:
    assert _free_slots(engines["a"]) == (20 + 5) // 2
    assert _free_slots(engines["b"]) == (4 + 2) // 2


def test_an_engine_has_at_least_one_slot() -> None:
    engine = MagicMock(spec=Engine)
    session_slots.add_session_slots(engine, {"pool_size": 1, "max_overflow": 0})
    assert _free_slots(engine) == 1


def test_an_engine_without_a_pool_has_no_limit() -> None:
    engine = MagicMock(spec=Engine)
    session_slots.add_session_slots(engine, {})
    with session_slots.session_slot(engine), session_slots.session_slot(engine):
        pass


def test_a_full_engine_does_not_delay_the_tenants_of_another(
    engines: dict[str, Engine],
) -> None:
    admitted = threading.Event()

    def turn(tenant: str) -> None:
        with _as_tenant(tenant), nested_session_slot():
            admitted.set()

    with _hold_every_slot(engines["b"]) as give_back:
        other = threading.Thread(target=turn, args=("a",), daemon=True)
        other.start()
        assert admitted.wait(5)
        other.join(5)

        admitted.clear()
        same = threading.Thread(target=turn, args=("b",), daemon=True)
        same.start()
        assert not admitted.wait(0.3)
        give_back()
        assert admitted.wait(5)
        same.join(5)


@pytest.mark.parametrize("work", [_prepare, _build_tools])
def test_a_turn_waits_for_a_slot_before_its_first_connection(
    engines: dict[str, Engine], work: Callable[[MagicMock], None]
) -> None:
    opened = threading.Event()
    free = _free_slots(engines["a"])

    def open_session(*_args: object, **_kwargs: object) -> None:
        opened.set()
        raise _Opened

    def run() -> None:
        with _as_tenant("a"), pytest.raises(_Opened):
            work(MagicMock(side_effect=open_session))

    with _hold_every_slot(engines["a"]) as give_back:
        turn = threading.Thread(target=run, daemon=True)
        turn.start()
        assert not opened.wait(0.3)
        give_back()
        assert opened.wait(10)
        turn.join(10)
    # A turn that fails gives its slot back.
    assert _free_slots(engines["a"]) == free


def test_stop_ends_a_turn_that_waits_to_build_its_tools(
    engines: dict[str, Engine],
) -> None:
    signal = CancellationSignal()
    opens = MagicMock()
    ended = threading.Event()

    def run() -> None:
        with (
            _as_tenant("a"),
            cancellation_scope(signal),
            pytest.raises(AgentCancelled),
        ):
            _build_tools(opens)
        ended.set()

    # Every slot stays taken: only the Stop can end the wait.
    with _hold_every_slot(engines["a"]):
        turn = threading.Thread(target=run, daemon=True)
        turn.start()
        assert not ended.wait(0.3)
        signal.cancel("user")
        assert ended.wait(1)
    opens.assert_not_called()


def test_a_stop_that_comes_with_the_slot_opens_no_session(
    engines: dict[str, Engine],
) -> None:
    signal = CancellationSignal()
    signal.cancel("user")
    opens = MagicMock()
    free = _free_slots(engines["a"])
    with (
        _as_tenant("a"),
        cancellation_scope(signal),
        pytest.raises(AgentCancelled),
    ):
        _build_tools(opens)
    opens.assert_not_called()
    assert _free_slots(engines["a"]) == free
