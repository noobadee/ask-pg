"""Tests for the session store, with the database mocked."""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from psycopg import errors

from app.answer import Answer, Source
from app.session_store import (
    MAX_TURNS,
    Session,
    SessionChangedError,
    SessionStore,
    Turn,
)

TURN = Turn("q", Answer(text="a [1]", sources=(Source(1, "u"),), answered=True))


def make_store() -> tuple[SessionStore, MagicMock]:
    """Build a store over a mocked pool.

    Returns:
        The store and the mocked connection.
    """

    pool = MagicMock()
    connection = pool.connection.return_value.__enter__.return_value
    return SessionStore(pool), connection


def test_open_returns_saved_turns() -> None:
    store, connection = make_store()
    session_id = uuid4()
    cursor = connection.execute.return_value
    cursor.fetchone.return_value = (session_id,)
    cursor.fetchall.return_value = [("q", "a [1]", True, [{"number": 1, "url": "u"}])]

    session = store.open("user")

    assert session == Session(session_id, (TURN,))


def test_open_raises_when_session_vanishes() -> None:
    store, connection = make_store()
    connection.execute.return_value.fetchone.return_value = None

    with pytest.raises(SessionChangedError):
        store.open("user")


@pytest.mark.parametrize("error", [errors.ForeignKeyViolation, errors.UniqueViolation])
def test_add_turn_reports_a_changed_session(error: type[Exception]) -> None:
    store, connection = make_store()
    connection.execute.side_effect = error()

    with pytest.raises(SessionChangedError):
        store.add_turn(uuid4(), TURN)


def test_delete_targets_only_the_user() -> None:
    store, connection = make_store()

    store.delete("user")

    assert connection.execute.call_args.args[1] == ("user",)


@pytest.mark.parametrize(("count", "full"), [(MAX_TURNS - 1, False), (MAX_TURNS, True)])
def test_session_is_full_at_the_limit(count: int, full: bool) -> None:
    session = Session(uuid4(), (TURN,) * count)

    assert session.is_full is full
