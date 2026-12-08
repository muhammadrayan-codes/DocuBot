import json
import sqlite3
import time
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent / "chat_memory.db"
MAX_MESSAGES_PER_SESSION = 200


class ChatMemory:
    """SQLite-backed session and message store for multi-turn chat history."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        created_at INTEGER,
                        last_active INTEGER
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                        role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        sources TEXT,
                        created_at INTEGER
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_session
                        ON messages(session_id, id);
                    """
                )
        finally:
            conn.close()

    def add_message(self, sid, role, content, sources=None):
        """Append a message to a session, storing only chunk headings as JSON sources."""
        now = int(time.time())
        sources_json = None
        if sources is not None:
            headings = [str(s).split("\n", 1)[0] for s in sources]
            sources_json = json.dumps(headings)

        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (id, created_at, last_active) VALUES (?, ?, ?)",
                    (sid, now, now),
                )
                conn.execute(
                    "UPDATE sessions SET last_active = ? WHERE id = ?",
                    (now, sid),
                )
                conn.execute(
                    """
                    INSERT INTO messages (session_id, role, content, sources, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, role, content, sources_json, now),
                )
                conn.execute(
                    """
                    DELETE FROM messages
                    WHERE session_id = ?
                      AND id NOT IN (
                          SELECT id FROM messages
                          WHERE session_id = ?
                          ORDER BY id DESC
                          LIMIT ?
                      )
                    """,
                    (sid, sid, MAX_MESSAGES_PER_SESSION),
                )
        finally:
            conn.close()

    def get_recent(self, sid, limit):
        """Return up to `limit` most recent messages as {role, content} dicts, oldest first."""
        if limit <= 0:
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (sid, limit),
            ).fetchall()
        finally:
            conn.close()

        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def get_all(self, sid):
        """Return all messages for a session as {role, content, sources} dicts, oldest first."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT role, content, sources
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (sid,),
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "role": role,
                "content": content,
                "sources": json.loads(sources) if sources is not None else [],
            }
            for role, content, sources in rows
        ]

    def clear(self, sid):
        """Delete a session and its messages."""
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        finally:
            conn.close()

    def purge_old(self, ttl_hours=24):
        """Delete sessions inactive longer than `ttl_hours` (messages cascade)."""
        cutoff = int(time.time()) - int(ttl_hours * 3600)
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute("DELETE FROM sessions WHERE last_active < ?", (cutoff,))
                return cur.rowcount
        finally:
            conn.close()
