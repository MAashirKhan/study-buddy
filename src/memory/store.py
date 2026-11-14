"""Per-student long-term memory (SQLite metadata + float32 vectors)."""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.rag import search as search_mod

DB_PATH: Path = Path("data/memory.sqlite")

_encoder: Callable[[str], np.ndarray] | None = None


def set_db_path(path: Path | str | None = None) -> None:
    """Point the store at another SQLite file (used by tests)."""
    global DB_PATH
    if path is not None:
        DB_PATH = Path(path)


def set_encoder(encoder: Callable[[str], np.ndarray] | None) -> None:
    """Inject a text encoder (avoids the real MiniLM model in tests)."""
    global _encoder
    _encoder = encoder


def reset_module() -> None:
    """Clear injectable encoder (tests)."""
    global _encoder
    _encoder = None


def _encode(text: str) -> np.ndarray:
    if _encoder is not None:
        q = np.asarray(_encoder(text), dtype=np.float32)
    else:
        q = search_mod._encode_query(text)
    if q.ndim != 1:
        q = q.reshape(-1)
    return np.asarray(q, dtype=np.float32)


def _vec_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes(order="C")


def _blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memories ("
        "  id TEXT PRIMARY KEY,"
        "  student_id TEXT NOT NULL,"
        "  type TEXT NOT NULL,"
        "  topic TEXT NOT NULL,"
        "  text TEXT NOT NULL,"
        "  importance REAL NOT NULL,"
        "  created_day INTEGER NOT NULL,"
        "  last_used_day INTEGER NOT NULL,"
        "  count INTEGER NOT NULL,"
        "  vec BLOB NOT NULL"
        ")"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_student "
        "ON memories(student_id)"
    )
    return conn


def _row_to_record(row: tuple[Any, ...]) -> dict[str, Any]:
    (
        rid,
        student_id,
        mtype,
        topic,
        text,
        importance,
        created_day,
        last_used_day,
        count,
        vec_blob,
    ) = row
    return {
        "id": str(rid),
        "student_id": str(student_id),
        "type": str(mtype),
        "topic": str(topic),
        "text": str(text),
        "importance": float(importance),
        "created_day": int(created_day),
        "last_used_day": int(last_used_day),
        "count": int(count),
        "vec": _blob_to_vec(vec_blob),
    }


def save(record: dict[str, Any]) -> dict[str, Any]:
    """
    Insert or replace one memory record.

    Fills ``id`` / ``vec`` / ``count`` / ``last_used_day`` when missing.
    """
    out = dict(record)
    if not out.get("id"):
        out["id"] = str(uuid.uuid4())
    if out.get("count") is None:
        out["count"] = 0
    if out.get("last_used_day") is None:
        out["last_used_day"] = int(out["created_day"])
    if out.get("vec") is None:
        out["vec"] = _encode(str(out["text"]))
    else:
        out["vec"] = np.asarray(out["vec"], dtype=np.float32).reshape(-1)

    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO memories ("
            "  id, student_id, type, topic, text, importance,"
            "  created_day, last_used_day, count, vec"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(out["id"]),
                str(out["student_id"]),
                str(out["type"]),
                str(out["topic"]),
                str(out["text"]),
                float(out["importance"]),
                int(out["created_day"]),
                int(out["last_used_day"]),
                int(out["count"]),
                _vec_to_blob(out["vec"]),
            ),
        )
        conn.commit()
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def score(
    rec: dict[str, Any],
    q_vec: np.ndarray,
    today: int,
    a: float = 1.0,
    b: float = 0.5,
    g: float = 0.3,
    lam: float = 0.05,
) -> float:
    """Relevance + recency + importance score for one record."""
    cos = _cosine(rec["vec"], q_vec)
    age = max(0, int(today) - int(rec["last_used_day"]))
    recency = math.exp(-float(lam) * float(age))
    imp = float(rec["importance"]) / 10.0
    return float(a) * cos + float(b) * recency + float(g) * imp


def all_records(student_id: str) -> list[dict[str, Any]]:
    """Return every stored memory for ``student_id``."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, student_id, type, topic, text, importance,"
            "       created_day, last_used_day, count, vec"
            " FROM memories WHERE student_id = ?",
            (str(student_id),),
        ).fetchall()
    return [_row_to_record(row) for row in rows]


def recall(
    student_id: str,
    query: str,
    today: int,
    k: int = 4,
) -> list[dict[str, Any]]:
    """
    Return top-k memories by ``score`` and set their ``last_used_day`` to today.
    """
    if k <= 0:
        return []

    records = all_records(student_id)
    if not records:
        return []

    q_vec = _encode(query)
    ranked = sorted(
        records,
        key=lambda rec: score(rec, q_vec, today),
        reverse=True,
    )
    top = ranked[: min(k, len(ranked))]
    ids = [str(rec["id"]) for rec in top]

    with _connect() as conn:
        for rid in ids:
            conn.execute(
                "UPDATE memories SET last_used_day = ? WHERE id = ?",
                (int(today), rid),
            )
        conn.commit()

    for rec in top:
        rec["last_used_day"] = int(today)
    return top


def reset(student_id: str) -> None:
    """Delete all memories for one student."""
    with _connect() as conn:
        conn.execute(
            "DELETE FROM memories WHERE student_id = ?",
            (str(student_id),),
        )
        conn.commit()


def reset_all() -> None:
    """Delete every memory row."""
    with _connect() as conn:
        conn.execute("DELETE FROM memories")
        conn.commit()
