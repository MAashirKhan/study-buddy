"""Forget / merge / decay long-term memories after a session."""

from __future__ import annotations

import math
import re
import uuid
from collections import defaultdict
from typing import Any

import numpy as np

from src import trace
from src.memory import store as store_mod
from src.memory.store import _cosine, _row_to_record, _vec_to_blob

MERGE_SIM = 0.85
DECAY_RATE = 0.25
FORGET_THRESHOLD = 0.30
MIN_AGE_DAYS = 3
OVERWRITE_SESSIONS = 2

_STREAK_TABLE = "topic_correct_streak"
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _ensure_streak_table(conn: Any) -> None:
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_STREAK_TABLE} ("
        "  student_id TEXT NOT NULL,"
        "  topic TEXT NOT NULL,"
        "  correct_sessions_since_last_wrong INTEGER NOT NULL,"
        "  PRIMARY KEY (student_id, topic)"
        ")"
    )


def _get_streak(conn: Any, student_id: str, topic: str) -> int:
    _ensure_streak_table(conn)
    row = conn.execute(
        f"SELECT correct_sessions_since_last_wrong FROM {_STREAK_TABLE}"
        " WHERE student_id = ? AND topic = ?",
        (student_id, topic),
    ).fetchone()
    return int(row[0]) if row else 0


def _set_streak(conn: Any, student_id: str, topic: str, value: int) -> None:
    _ensure_streak_table(conn)
    conn.execute(
        f"INSERT INTO {_STREAK_TABLE}"
        " (student_id, topic, correct_sessions_since_last_wrong)"
        " VALUES (?, ?, ?)"
        " ON CONFLICT(student_id, topic) DO UPDATE SET"
        " correct_sessions_since_last_wrong = excluded.correct_sessions_since_last_wrong",
        (student_id, topic, int(value)),
    )


def _load_records(conn: Any, student_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, student_id, type, topic, text, importance,"
        "       created_day, last_used_day, count, vec, outcome"
        " FROM memories WHERE student_id = ?",
        (str(student_id),),
    ).fetchall()
    return [_row_to_record(row) for row in rows]


def _update_counters(
    conn: Any,
    student_id: str,
    session_results: list[dict[str, Any]],
) -> None:
    """Per topic: any wrong → 0; else if any correct → +1."""
    by_topic: dict[str, list[bool]] = defaultdict(list)
    for row in session_results:
        topic = str(row["topic"])
        by_topic[topic].append(bool(row["correct"]))

    for topic, outcomes in by_topic.items():
        if any(not c for c in outcomes):
            _set_streak(conn, student_id, topic, 0)
        elif any(outcomes):
            _set_streak(conn, student_id, topic, _get_streak(conn, student_id, topic) + 1)


def _is_rule_wrong(rec: dict[str, Any]) -> bool:
    expected = f"Day {int(rec['created_day'])}: answered {rec['topic']} wrong"
    return str(rec["text"]) == expected


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def _tfidf_cosine(a: str, b: str) -> float:
    """Local TF-IDF cosine over two texts (no embedding API)."""
    docs = [_tokenize(a), _tokenize(b)]
    if not docs[0] or not docs[1]:
        return 0.0
    df: dict[str, int] = defaultdict(int)
    for toks in docs:
        for term in set(toks):
            df[term] += 1
    n_docs = 2.0
    vecs: list[dict[str, float]] = []
    for toks in docs:
        tf: dict[str, int] = defaultdict(int)
        for t in toks:
            tf[t] += 1
        length = float(len(toks))
        weighted: dict[str, float] = {}
        for term, count in tf.items():
            idf = math.log((n_docs + 1.0) / (float(df[term]) + 1.0)) + 1.0
            weighted[term] = (count / length) * idf
        vecs.append(weighted)

    terms = set(vecs[0]) | set(vecs[1])
    if not terms:
        return 0.0
    v0 = np.array([vecs[0].get(t, 0.0) for t in terms], dtype=np.float32)
    v1 = np.array([vecs[1].get(t, 0.0) for t in terms], dtype=np.float32)
    return _cosine(v0, v1)


def _record_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    va = a.get("vec")
    vb = b.get("vec")
    if va is None or vb is None:
        return _tfidf_cosine(str(a["text"]), str(b["text"]))
    va_arr = np.asarray(va, dtype=np.float32).reshape(-1)
    vb_arr = np.asarray(vb, dtype=np.float32).reshape(-1)
    if va_arr.size == 0 or vb_arr.size == 0:
        return _tfidf_cosine(str(a["text"]), str(b["text"]))
    return _cosine(va_arr, vb_arr)


def _should_merge(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["student_id"] != b["student_id"]:
        return False
    if a["type"] != b["type"] or a["topic"] != b["topic"]:
        return False
    if _record_similarity(a, b) > MERGE_SIM:
        return True
    if int(a["created_day"]) != int(b["created_day"]):
        return False
    rule_a, rule_b = _is_rule_wrong(a), _is_rule_wrong(b)
    return rule_a != rule_b


def _merge_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Combine a merge component into one keeper record.

    Default: newest ``created_day`` text, tie-break highest id.
    Same-day LLM+rule pair: keep the LLM record (richer text) regardless of
    id/write order. Outcome is still "wrong wins".
    """
    keeper = max(
        records,
        key=lambda r: (int(r["created_day"]), str(r["id"])),
    )
    same_day = len({int(r["created_day"]) for r in records}) == 1
    rules = [r for r in records if _is_rule_wrong(r)]
    llms = [r for r in records if not _is_rule_wrong(r)]
    if same_day and rules and llms:
        # Fairness: LLM text wins for same-day LLM+rule, insert order ignored.
        keeper = max(
            llms,
            key=lambda r: (int(r["created_day"]), str(r["id"])),
        )

    keeper = dict(keeper)
    keeper["importance"] = max(float(r["importance"]) for r in records)
    keeper["count"] = sum(int(r["count"]) for r in records)
    keeper["last_used_day"] = max(int(r["last_used_day"]) for r in records)
    # Wrong wins; otherwise keep the newest record's outcome.
    if any(str(r.get("outcome")) == "wrong" for r in records):
        keeper["outcome"] = "wrong"
    else:
        keeper["outcome"] = str(keeper.get("outcome") or "neutral")
    return keeper


def _connected_components(
    records: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(records[i], records[j]):
                union(i, j)

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, rec in enumerate(records):
        groups[find(i)].append(rec)
    return list(groups.values())


def _delete_ids(conn: Any, ids: list[str]) -> None:
    for rid in ids:
        conn.execute("DELETE FROM memories WHERE id = ?", (rid,))


def _merge_near_duplicates(conn: Any, student_id: str) -> int:
    records = _load_records(conn, student_id)
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_key[(str(rec["type"]), str(rec["topic"]))].append(rec)

    deleted = 0
    for group in by_key.values():
        if len(group) < 2:
            continue
        for component in _connected_components(group):
            if len(component) < 2:
                continue
            keeper = _merge_group(component)
            drop_ids = [
                str(r["id"]) for r in component if str(r["id"]) != str(keeper["id"])
            ]
            conn.execute(
                "UPDATE memories SET importance = ?, count = ?, last_used_day = ?,"
                " outcome = ? WHERE id = ?",
                (
                    float(keeper["importance"]),
                    int(keeper["count"]),
                    int(keeper["last_used_day"]),
                    str(keeper["outcome"]),
                    str(keeper["id"]),
                ),
            )
            _delete_ids(conn, drop_ids)
            deleted += len(drop_ids)
    return deleted


def _local_hash_vec(text: str, dim: int) -> np.ndarray:
    """Deterministic bag-hash vector (no embedding model / API)."""
    v = np.zeros(int(dim), dtype=np.float32)
    for tok in _tokenize(text):
        v[hash(tok) % int(dim)] += 1.0
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v /= norm
    return v


def _vector_for_new_text(
    conn: Any,
    student_id: str,
    text: str,
    donor_vec: np.ndarray | None,
) -> np.ndarray:
    """Prefer injected test encoder or a donor vec; never call MiniLM here."""
    if store_mod._encoder is not None:
        return np.asarray(store_mod._encode(text), dtype=np.float32).reshape(-1)
    if donor_vec is not None:
        return np.asarray(donor_vec, dtype=np.float32).reshape(-1)
    existing = _load_records(conn, student_id)
    dim = int(existing[0]["vec"].shape[0]) if existing else 384
    return _local_hash_vec(text, dim)


def _insert_memory(conn: Any, record: dict[str, Any]) -> None:
    out = dict(record)
    if not out.get("id"):
        out["id"] = str(uuid.uuid4())
    if out.get("count") is None:
        out["count"] = 0
    if out.get("last_used_day") is None:
        out["last_used_day"] = int(out["created_day"])
    out["outcome"] = store_mod._normalize_outcome(out.get("outcome"))
    out["vec"] = np.asarray(out["vec"], dtype=np.float32).reshape(-1)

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


def _overwrite_stale(
    conn: Any,
    student_id: str,
    today: int,
    session_results: list[dict[str, Any]],
) -> int:
    by_topic: dict[str, list[bool]] = defaultdict(list)
    for row in session_results:
        by_topic[str(row["topic"])].append(bool(row["correct"]))

    overwritten = 0
    for topic, outcomes in by_topic.items():
        if any(not c for c in outcomes):
            continue
        if not any(outcomes):
            continue
        streak = _get_streak(conn, student_id, topic)
        if streak < OVERWRITE_SESSIONS:
            continue

        wrong_recs = [
            r
            for r in _load_records(conn, student_id)
            if str(r["topic"]) == topic and str(r.get("outcome")) == "wrong"
        ]
        donor = (
            np.asarray(wrong_recs[0]["vec"], dtype=np.float32)
            if wrong_recs
            else None
        )
        if wrong_recs:
            _delete_ids(conn, [str(r["id"]) for r in wrong_recs])
            overwritten += len(wrong_recs)
        text = (
            f"Day {today}: now answers {topic} correctly "
            "(was weak before)"
        )
        _insert_memory(
            conn,
            {
                "student_id": student_id,
                "type": "semantic",
                "topic": topic,
                "text": text,
                "importance": 5,
                "created_day": today,
                "last_used_day": today,
                "count": 0,
                "outcome": "correct",
                "vec": _vector_for_new_text(conn, student_id, text, donor),
            },
        )
    return overwritten


def _decay_score(rec: dict[str, Any], today: int) -> float:
    age = int(today) - int(rec["last_used_day"])
    return (
        0.5 * math.exp(-DECAY_RATE * float(age))
        + 0.3 * float(rec["importance"]) / 10.0
    )


def _decay(conn: Any, student_id: str, today: int) -> int:
    to_drop: list[str] = []
    for rec in _load_records(conn, student_id):
        age = int(today) - int(rec["created_day"])
        if age < MIN_AGE_DAYS:
            continue
        if _decay_score(rec, today) < FORGET_THRESHOLD:
            to_drop.append(str(rec["id"]))
    _delete_ids(conn, to_drop)
    return len(to_drop)


def forget(
    student_id: str,
    today: int,
    session_results: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Update streaks, merge duplicates, overwrite stale weak facts, decay.

    Returns ``merged``, ``overwritten``, ``decayed``, ``size_after`` counts.
    """
    with store_mod._connect() as conn:
        _ensure_streak_table(conn)
        _update_counters(conn, student_id, session_results)
        merged = _merge_near_duplicates(conn, student_id)
        overwritten = _overwrite_stale(conn, student_id, int(today), session_results)
        decayed = _decay(conn, student_id, int(today))
        size_after = len(_load_records(conn, student_id))
        conn.commit()

    result = {
        "merged": int(merged),
        "overwritten": int(overwritten),
        "decayed": int(decayed),
        "size_after": int(size_after),
    }
    trace.log(
        run_id=f"memory_{student_id}",
        step="forget",
        kind="forget",
        data={"student_id": student_id, "day": int(today), **result},
    )
    return result
