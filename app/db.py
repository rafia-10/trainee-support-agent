"""Thin database layer: Postgres + pgvector in prod, SQLite for local dev and tests.

SQL is written once with %s placeholders; SQLite gets them translated to ?.
Vector search runs in Postgres (<=> cosine distance) or in numpy on SQLite.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

MIGRATIONS = Path(__file__).resolve().parent.parent / "db" / "migrations"


def now() -> float:
    return time.time()


def _to_sqlite(sql: str) -> str:
    return sql.replace("%s", "?")


def _vec_blob(v: Iterable[float] | None) -> bytes | None:
    if v is None:
        return None
    return np.asarray(list(v), dtype=np.float32).tobytes()


def _blob_vec(b: bytes | None) -> np.ndarray | None:
    if b is None:
        return None
    return np.frombuffer(b, dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Database:
    def __init__(self, url: str):
        self.url = url
        self.is_pg = url.startswith("postgres")
        self._lock = threading.RLock()
        self._local = threading.local()
        if not self.is_pg:
            path = url.split("sqlite:///", 1)[-1] if url.startswith("sqlite") else url
            self._sqlite_path = path or ":memory:"
            # One shared connection; SQLite is the single-process dev fallback.
            self._sqlite = sqlite3.connect(self._sqlite_path, check_same_thread=False)
            self._sqlite.row_factory = sqlite3.Row
            self._sqlite.execute("PRAGMA foreign_keys=ON")
            self._sqlite.execute("PRAGMA journal_mode=WAL")

    # ---------- connections ----------
    def _pg(self):
        conn = getattr(self._local, "conn", None)
        if conn is None or conn.closed:
            import psycopg
            from psycopg.rows import dict_row
            from pgvector.psycopg import register_vector

            conn = psycopg.connect(self.url, autocommit=True, row_factory=dict_row)
            try:
                register_vector(conn)
            except Exception:
                # vector type not created yet (first migrate); registered after.
                pass
            self._local.conn = conn
        return conn

    def execute(self, sql: str, params: tuple | list = ()) -> None:
        if self.is_pg:
            self._pg().execute(sql, params)
        else:
            with self._lock:
                self._sqlite.execute(_to_sqlite(sql), params)
                self._sqlite.commit()

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        if self.is_pg:
            return list(self._pg().execute(sql, params).fetchall())
        with self._lock:
            cur = self._sqlite.execute(_to_sqlite(sql), params)
            rows = [dict(r) for r in cur.fetchall()]
            self._sqlite.commit()
            return rows

    def one(self, sql: str, params: tuple | list = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def insert(self, table: str, row: dict) -> int:
        row = {k: self._adapt(k, v) for k, v in row.items()}
        cols = ", ".join(row)
        ph = ", ".join(["%s"] * len(row))
        r = self.one(f"INSERT INTO {table} ({cols}) VALUES ({ph}) RETURNING id", tuple(row.values()))
        return int(r["id"])

    def update(self, table: str, id_: int, **fields) -> None:
        fields = {k: self._adapt(k, v) for k, v in fields.items()}
        sets = ", ".join(f"{k} = %s" for k in fields)
        self.execute(f"UPDATE {table} SET {sets} WHERE id = %s", (*fields.values(), id_))

    def _adapt(self, key: str, v: Any) -> Any:
        if key == "embedding":
            if v is None:
                return None
            if self.is_pg:
                return np.asarray(list(v), dtype=np.float32)
            return _vec_blob(v)
        if isinstance(v, (list, dict)):
            return json.dumps(v)
        return v

    def vec(self, v: Any) -> np.ndarray | None:
        """Read an embedding column back as a numpy array."""
        if v is None:
            return None
        if isinstance(v, (bytes, bytearray, memoryview)):
            return _blob_vec(bytes(v))
        if hasattr(v, "to_numpy"):  # pgvector.Vector
            return np.asarray(v.to_numpy(), dtype=np.float32)
        if isinstance(v, str):  # '[0.1,0.2,...]' if the type was not registered
            return np.asarray(json.loads(v), dtype=np.float32)
        return np.asarray(v, dtype=np.float32)

    # ---------- migrations ----------
    def migrate(self, dim: int) -> None:
        sql = (MIGRATIONS / "001_init.sql").read_text().replace("{DIM}", str(dim))
        if not self.is_pg:
            sql = sql.replace("CREATE EXTENSION IF NOT EXISTS vector;", "")
            sql = sql.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
            sql = re.sub(r"vector\(\d+\)", "BLOB", sql)
            sql = sql.replace("DOUBLE PRECISION", "REAL")
            with self._lock:
                self._sqlite.executescript(sql)
                self._sqlite.commit()
        else:
            conn = self._pg()
            for stmt in _split_sql(sql):
                conn.execute(stmt)
            from pgvector.psycopg import register_vector

            register_vector(conn)

    # ---------- key/value ----------
    def kv_get(self, key: str, default: str | None = None) -> str | None:
        r = self.one("SELECT value FROM kv WHERE key = %s", (key,))
        return r["value"] if r else default

    def kv_set(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO kv (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (key, value),
        )

    # ---------- vector search ----------
    def nearest_chunks(self, emb: np.ndarray, k: int = 10, kinds: tuple[str, ...] = ("facts", "answers")) -> list[dict]:
        """Top-k memory chunks by cosine similarity, each with a 'score' in [-1, 1]."""
        ph = ", ".join(["%s"] * len(kinds))
        if self.is_pg:
            rows = self.query(
                f"SELECT id, source_path, chunk_no, kind, category, title, text, url, dated, "
                f"1 - (embedding <=> %s) AS score FROM memory_chunks WHERE kind IN ({ph}) "
                f"ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(emb, dtype=np.float32), *kinds, np.asarray(emb, dtype=np.float32), k),
            )
            for r in rows:
                r["score"] = float(r["score"])
            return rows
        rows = self.query(
            f"SELECT id, source_path, chunk_no, kind, category, title, text, url, dated, embedding "
            f"FROM memory_chunks WHERE kind IN ({ph})",
            kinds,
        )
        for r in rows:
            r["score"] = cosine(emb, self.vec(r.pop("embedding")))
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:k]

    def keyword_chunks(self, text: str, k: int = 10, kinds: tuple[str, ...] = ("facts", "answers")) -> list[dict]:
        """Keyword search, so exact error strings and names are not missed by embeddings."""
        ph = ", ".join(["%s"] * len(kinds))
        if self.is_pg:
            return self.query(
                f"SELECT id, source_path, chunk_no, kind, category, title, text, url, dated, "
                f"ts_rank(to_tsvector('english', title || ' ' || text), plainto_tsquery('english', %s)) AS kw "
                f"FROM memory_chunks WHERE kind IN ({ph}) AND "
                f"to_tsvector('english', title || ' ' || text) @@ plainto_tsquery('english', %s) "
                f"ORDER BY kw DESC LIMIT %s",
                (text, *kinds, text, k),
            )
        terms = {t for t in re.findall(r"[a-z0-9_\-\.]{3,}", text.lower()) if t not in _STOP}
        if not terms:
            return []
        rows = self.query(
            f"SELECT id, source_path, chunk_no, kind, category, title, text, url, dated "
            f"FROM memory_chunks WHERE kind IN ({ph})",
            kinds,
        )
        scored = []
        for r in rows:
            body = (r["title"] + " " + r["text"]).lower()
            hits = sum(1 for t in terms if t in body)
            if hits:
                r["kw"] = hits / len(terms)
                scored.append(r)
        scored.sort(key=lambda r: r["kw"], reverse=True)
        return scored[:k]

    def chunk_embedding(self, chunk_id: int) -> np.ndarray | None:
        r = self.one("SELECT embedding FROM memory_chunks WHERE id = %s", (chunk_id,))
        return self.vec(r["embedding"]) if r else None


_STOP = set(
    "the and for you are with this that what when where how why can not but have has was were "
    "does did from your our into any all get got its it's just then than they them there here "
    "about would could should will been being which who whom also only very still".split()
)


def _split_sql(sql: str) -> list[str]:
    out = []
    for part in sql.split(";"):
        lines = [l for l in part.splitlines() if not l.strip().startswith("--")]
        stmt = "\n".join(lines).strip()
        if stmt:
            out.append(stmt)
    return out
