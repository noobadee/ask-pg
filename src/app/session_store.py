"""Store each user's current conversation in PostgreSQL."""

from dataclasses import asdict, dataclass
from uuid import UUID

from psycopg import errors
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.answer import Answer, Source

# Must match the turn_number check in src/sql/003_sessions.sql.
MAX_TURNS = 10


class SessionFullError(Exception):
    """The session already holds the maximum number of turns."""


class SessionChangedError(Exception):
    """The session was deleted, or another request saved this turn first."""


@dataclass(frozen=True)
class Turn:
    """One completed question and its answer.

    Attributes:
        question: The user's question.
        answer: The answer that was shown.
    """

    question: str
    answer: Answer


@dataclass(frozen=True)
class Session:
    """A user's current conversation.

    Attributes:
        id: Session identifier.
        turns: Completed turns, oldest first.
    """

    id: UUID
    turns: tuple[Turn, ...]

    @property
    def is_full(self) -> bool:
        """Whether no further question is allowed."""

        return len(self.turns) >= MAX_TURNS


class SessionStore:
    """Read and write conversations through the rag_sessions role."""

    def __init__(self, pool: ConnectionPool) -> None:
        """Keep the pool.

        Args:
            pool: Connections that log in as rag_sessions.
        """

        self._pool = pool

    def close(self) -> None:
        """Close the pool."""

        self._pool.close()

    def open(self, user_id: str) -> Session:
        """Return the user's session, creating an empty one if needed.

        Args:
            user_id: Verified Clerk user id.

        Returns:
            The session with its turns.

        Raises:
            psycopg.Error: If the database fails.
            SessionChangedError: If the session is deleted while being opened.
        """

        with self._pool.connection() as connection:
            connection.execute(
                "INSERT INTO sessions (user_id) VALUES (%s) "
                "ON CONFLICT (user_id) DO NOTHING",
                (user_id,),
            )
            row = connection.execute(
                "SELECT id FROM sessions WHERE user_id = %s", (user_id,)
            ).fetchone()
            if row is None:
                raise SessionChangedError("The session was deleted")
            rows = connection.execute(
                "SELECT question, answer, answered, sources FROM turns "
                "WHERE session_id = %s ORDER BY turn_number",
                (row[0],),
            ).fetchall()

        turns = tuple(
            Turn(
                question=question,
                answer=Answer(
                    text=text,
                    sources=tuple(Source(**source) for source in sources),
                    answered=answered,
                ),
            )
            for question, text, answered, sources in rows
        )

        return Session(id=row[0], turns=turns)

    def add_turn(self, session_id: UUID, turn: Turn) -> None:
        """Append a completed turn to a session.

        Args:
            session_id: Id from open(), so that an answer which finishes after
                New session is not added to the new conversation.
            turn: The question and its answer.

        Raises:
            SessionFullError: If the session is full.
            SessionChangedError: If the session is gone or the turn collided.
            psycopg.Error: If the database fails.
        """

        sources = Jsonb([asdict(source) for source in turn.answer.sources])
        try:
            with self._pool.connection() as connection:
                connection.execute(
                    "INSERT INTO turns (session_id, turn_number, question, "
                    "answer, answered, sources) "
                    "SELECT %s, COALESCE(MAX(turn_number), 0) + 1, %s, %s, %s, %s "
                    "FROM turns WHERE session_id = %s",
                    (
                        session_id,
                        turn.question,
                        turn.answer.text,
                        turn.answer.answered,
                        sources,
                        session_id,
                    ),
                )
        except errors.CheckViolation as error:
            if error.diag.constraint_name != "turns_turn_number_check":
                raise
            raise SessionFullError("The session is full") from error
        except (errors.ForeignKeyViolation, errors.UniqueViolation) as error:
            raise SessionChangedError("The turn could not be saved") from error

    def delete(self, user_id: str) -> None:
        """Delete the user's session and all its turns.

        Args:
            user_id: Verified Clerk user id.

        Raises:
            psycopg.Error: If the database fails.
        """

        with self._pool.connection() as connection:
            connection.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
