"""SQLite state: turns in flight, issued tokens (only as HMAC hashes) and the consent lockout. One short-lived connection
per operation; every transition is a single guarded UPDATE."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tokens (
  hash TEXT PRIMARY KEY, kind TEXT NOT NULL, client_id TEXT NOT NULL, scopes TEXT NOT NULL, resource TEXT,
  expires_at INTEGER NOT NULL, family TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turns (
  id TEXT PRIMARY KEY, conversation TEXT NOT NULL, kind TEXT NOT NULL, state TEXT NOT NULL, result TEXT,
  created REAL NOT NULL, updated REAL NOT NULL);
"""


class Store:
    def __init__(self, state_dir: Path):
        self.dir = config.ensure_private_dir(state_dir)
        self.path = self.dir / "bridge.db"
        with self._conn() as c:
            c.executescript(SCHEMA)
        self.path.chmod(0o600)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ kv
    def kv_get(self, key: str, default: Any = None) -> Any:
        with self._conn() as c:
            row = c.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row["v"]) if row else default

    def kv_set(self, key: str, value: Any) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO kv(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, json.dumps(value)))

    # ------------------------------------------------------------------ turns
    def turn_start(self, *, conversation: str, kind: str, concurrent: int = config.MAX_CONCURRENT_TURNS) -> dict | str:
        """Reserve a turn. Returns the job, or why it is refused: `busy` (this conversation already has one in flight) or
        `full`. Atomic, so two requests cannot both take the last slot."""
        job_id, now = "t_" + secrets.token_hex(5), time.time()
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            running = [r["conversation"] for r in c.execute("SELECT conversation FROM turns WHERE state='thinking'")]
            refused = "busy" if conversation in running else "full" if len(running) >= concurrent else None
            if refused:
                c.execute("ROLLBACK")
                return refused
            c.execute("INSERT INTO turns(id, conversation, kind, state, created, updated) VALUES(?,?,?,?,?,?)",
                      (job_id, conversation, kind, "thinking", now, now))
            c.execute("COMMIT")
        return {"id": job_id, "conversation": conversation, "kind": kind, "state": "thinking", "result": None}

    def turn_finish(self, job_id: str, state: str, result: dict) -> None:
        assert state in ("ready", "error")
        with self._conn() as c:
            c.execute("UPDATE turns SET state=?, result=?, updated=? WHERE id=? AND state='thinking'",
                      (state, json.dumps(result, ensure_ascii=False), time.time(), job_id))

    def turn_get(self, job_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM turns WHERE id=?", (job_id,)).fetchone()
        return {**dict(row), "result": json.loads(row["result"]) if row["result"] else None} if row else None

    def turn_orphans(self) -> list[dict]:
        """Turns left `thinking` by a server that stopped: their thread is gone, so they will never finish."""
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM turns WHERE state='thinking'")]

    def turns_running(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM turns WHERE state='thinking'").fetchone()[0]

    # ------------------------------------------------------------------ tokens
    @staticmethod
    def token_hash(key: bytes, token: str) -> str:
        return hmac.new(key, token.encode(), hashlib.sha256).hexdigest()

    def save_token(self, *, key: bytes, token: str, kind: str, client_id: str, scopes: list[str], resource: str | None,
                   expires_at: int, family: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM tokens WHERE expires_at < ?", (int(time.time()),))
            c.execute("INSERT INTO tokens(hash, kind, client_id, scopes, resource, expires_at, family) VALUES(?,?,?,?,?,?,?)",
                      (self.token_hash(key, token), kind, client_id, " ".join(scopes), resource, expires_at, family))

    def load_token(self, *, key: bytes, token: str, kind: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM tokens WHERE hash=? AND kind=?", (self.token_hash(key, token), kind)).fetchone()
        return dict(row) if row and row["expires_at"] >= int(time.time()) else None

    def take_refresh(self, *, key: bytes, token: str) -> dict | None:
        """Consume a refresh token (single use) and drop its whole family: the old access token dies with it."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT * FROM tokens WHERE hash=? AND kind='refresh'", (self.token_hash(key, token),)).fetchone()
            if row is None or row["expires_at"] < int(time.time()):
                c.execute("ROLLBACK")
                return None
            c.execute("DELETE FROM tokens WHERE family=?", (row["family"],))
            c.execute("COMMIT")
        return dict(row)

    def revoke_family(self, family: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM tokens WHERE family=?", (family,))

    def revoke_all(self) -> int:
        with self._conn() as c:
            return c.execute("DELETE FROM tokens").rowcount
