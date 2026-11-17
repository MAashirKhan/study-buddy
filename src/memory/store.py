"""Per-student long-term memory (SQLite metadata + float32 vectors)."""

from __future__ import annotations

import math
import re
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.rag import search as search_mod

DB_PATH: Path = Path("data/memory.sqlite")

_encoder: Callable[[str], np.ndarray] | None = None

VALID_OUTCOMES = frozenset({"wrong", "correct", "neutral"})
_NOW_CORRECT = re.compile(r"now answers .+ correctly", re.IGNORECASE)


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


def _backfill_outcome_from_text(text: str) -> str:
    """One-time migration helper: map legacy text markers to outcome."""
    if _NOW_CORRECT.search(text or ""):
        return "correct"
    lower = (text or "").lower()
    if "wrong" in lower or "weak" in lower:
        return "wrong"
    return "neutral"


def _normalize_outcome(value: Any) -> str:
    if value is None:
        return "neutral"
    s = str(value).strip().lower()
    return s if s in VALID_OUTCOMES else "neutral"


def _ensure_outcome_column(conn: sqlite3.Connection) -> None:
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(memories)").fetchall()
    }
    if "outcome" in cols:
        return
    conn.execute(
        "ALTER TABLE memories ADD COLUMN outcome TEXT NOT NULL DEFAULT 'neutral'"
    )
    rows = conn.execute("SELECT id, text FROM memories").fetchall()
    for rid, text in rows:
        conn.execute(
            "UPDATE memories SET outcome = ? WHERE id = ?",
            (_backfill_outcome_from_text(str(text)), str(rid)),
        )


def _ensure_topic_scores_table(conn: sqlite3.Connection) -> None:
    """Planner scores live in the same DB so runs/seeds reset together."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS topic_scores ("
        "  student_id TEXT NOT NULL,"
        "  topic TEXT NOT NULL,"
        "  score INTEGER NOT NULL,"
        "  stage INTEGER NOT NULL,"
        "  next_review_day INTEGER NOT NULL,"
        "  last_seen_day INTEGER,"
        "  last_stage_day INTEGER,"
        "  PRIMARY KEY (student_id, topic)"
        ")"
    )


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
        "  vec BLOB NOT NULL,"
        "  outcome TEXT NOT NULL DEFAULT 'neutral'"
        ")"
    )
    _ensure_outcome_column(conn)
    _ensure_topic_scores_table(conn)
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
        outcome,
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
        "outcome": _normalize_outcome(outcome),
    }


def save(record: dict[str, Any]) -> dict[str, Any]:
    """
    Insert or replace one memory record.

    Fills ``id`` / ``vec`` / ``count`` / ``last_used_day`` / ``outcome``
    when missing.
    """
    out = dict(record)
    if not out.get("id"):
        out["id"] = str(uuid.uuid4())
    if out.get("count") is None:
        out["count"] = 0
    if out.get("last_used_day") is None:
        out["last_used_day"] = int(out["created_day"])
    out["outcome"] = _normalize_outcome(out.get("outcome"))
    if out.get("vec") is None:
        out["vec"] = _encode(str(out["text"]))
    else:
        out["vec"] = np.asarray(out["vec"], dtype=np.float32).reshape(-1)

    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO memories ("
            "  id, student_id, type, topic, text, importance,"
            "  created_day, last_used_day, count, vec, outcome"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                str(out["outcome"]),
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
            "       created_day, last_used_day, count, vec, outcome"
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
        # Forget-module streak counters live in the same DB when present.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS topic_correct_streak ("
            "  student_id TEXT NOT NULL,"
            "  topic TEXT NOT NULL,"
            "  correct_sessions_since_last_wrong INTEGER NOT NULL,"
            "  PRIMARY KEY (student_id, topic)"
            ")"
        )
        conn.execute(
            "DELETE FROM topic_correct_streak WHERE student_id = ?",
            (str(student_id),),
        )
        _ensure_topic_scores_table(conn)
        conn.execute(
            "DELETE FROM topic_scores WHERE student_id = ?",
            (str(student_id),),
        )
        conn.commit()


def reset_all() -> None:
    """Delete every memory row."""
    with _connect() as conn:
        conn.execute("DELETE FROM memories")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS topic_correct_streak ("
            "  student_id TEXT NOT NULL,"
            "  topic TEXT NOT NULL,"
            "  correct_sessions_since_last_wrong INTEGER NOT NULL,"
            "  PRIMARY KEY (student_id, topic)"
            ")"
        )
        conn.execute("DELETE FROM topic_correct_streak")
        _ensure_topic_scores_table(conn)
        conn.execute("DELETE FROM topic_scores")
        conn.commit()
