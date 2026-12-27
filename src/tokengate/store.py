"""SQLite storage for API keys and the request ledger.

A request goes through one of these paths:

    reserve() -> settle()   the provider answered, charge the real cost
    reserve() -> release()  the provider rejected it, charge nothing
    reserve() -> (nothing)  outcome unknown, the full reservation stays charged
"""

import hashlib
import secrets
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    key_hash    TEXT NOT NULL UNIQUE,
    budget_nano INTEGER NOT NULL CHECK (budget_nano >= 0)
);
CREATE TABLE IF NOT EXISTS requests (
    id            INTEGER PRIMARY KEY,
    key_id        INTEGER NOT NULL REFERENCES api_keys(id),
    month         TEXT NOT NULL,
    model         TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('reserved', 'settled', 'released')),
    charged_nano  INTEGER NOT NULL,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS requests_by_key_and_month ON requests (key_id, month);
"""


@dataclass(frozen=True)
class ApiKey:
    id: int
    name: str
    budget_nano: int


@dataclass(frozen=True)
class Usage:
    month: str
    budget_nano: int
    charged_nano: int
    requests: int
    input_tokens: int
    output_tokens: int

    @property
    def remaining_nano(self) -> int:
        return max(0, self.budget_nano - self.charged_nano)


class BudgetExceeded(Exception):
    pass


class DuplicateName(Exception):
    pass


def _hash(key: str) -> str:
    # Keys are 256 random bits, so they cannot be guessed from a fast hash.
    # Passwords would need a slow one such as Argon2.
    return hashlib.sha256(key.encode()).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Store:
    def __init__(self, path: Path, now: Callable[[], datetime] = _utc_now) -> None:
        self._path = path
        self._now = now
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: transactions start only where we write BEGIN.
        db = sqlite3.connect(self._path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
        finally:
            db.close()  # also rolls back a transaction that was not committed

    def _month(self) -> str:
        return self._now().strftime("%Y-%m")

    def create_key(self, name: str, budget_nano: int) -> str:
        """Create a key and return it. Only its hash is stored."""
        key = "tg_" + secrets.token_urlsafe(32)
        with self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO api_keys (name, key_hash, budget_nano) VALUES (?, ?, ?)",
                    (name, _hash(key), budget_nano),
                )
            except sqlite3.IntegrityError as error:
                raise DuplicateName(name) from error
        return key

    def find_key(self, key: str) -> ApiKey | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, name, budget_nano FROM api_keys WHERE key_hash = ?", (_hash(key),)
            ).fetchone()
        return ApiKey(**row) if row else None

    def reserve(self, key: ApiKey, model: str, amount_nano: int) -> int:
        """Hold budget for a request, or raise BudgetExceeded.

        BEGIN IMMEDIATE takes SQLite's write lock before the balance is read, so
        parallel requests wait for each other. Without a transaction, two could
        read the same balance and overspend together. With a plain BEGIN, SQLite
        prevents that, but one of them fails with "database is locked".
        """
        month = self._month()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            charged = db.execute(
                "SELECT COALESCE(SUM(charged_nano), 0) FROM requests "
                "WHERE key_id = ? AND month = ?",
                (key.id, month),
            ).fetchone()[0]
            if charged + amount_nano > key.budget_nano:
                raise BudgetExceeded
            cursor = db.execute(
                "INSERT INTO requests (key_id, month, model, status, charged_nano) "
                "VALUES (?, ?, ?, 'reserved', ?)",
                (key.id, month, model, amount_nano),
            )
            db.execute("COMMIT")
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def settle(
        self, request_id: int, cost_nano: int, input_tokens: int, output_tokens: int
    ) -> None:
        """Replace the reservation with the real cost."""
        with self._connect() as db:
            db.execute(
                "UPDATE requests SET status = 'settled', charged_nano = ?, "
                "input_tokens = ?, output_tokens = ? WHERE id = ? AND status = 'reserved'",
                (cost_nano, input_tokens, output_tokens, request_id),
            )

    def release(self, request_id: int) -> None:
        """Give the reservation back because the request was not billed."""
        with self._connect() as db:
            db.execute(
                "UPDATE requests SET status = 'released', charged_nano = 0 "
                "WHERE id = ? AND status = 'reserved'",
                (request_id,),
            )

    def usage(self, key: ApiKey) -> Usage:
        month = self._month()
        with self._connect() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(charged_nano), 0) AS charged_nano, COUNT(*) AS requests, "
                "COALESCE(SUM(input_tokens), 0) AS input_tokens, "
                "COALESCE(SUM(output_tokens), 0) AS output_tokens "
                "FROM requests WHERE key_id = ? AND month = ? AND status != 'released'",
                (key.id, month),
            ).fetchone()
        return Usage(month=month, budget_nano=key.budget_nano, **row)
