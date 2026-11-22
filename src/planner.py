"""Topic scores and spaced-repetition review planner (no LLM)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src import trace
from src.memory import store as store_mod

START_SCORE = 50
CORRECT_DELTA = 10
WRONG_DELTA = -15
WEAK_THRESHOLD = 50
REVIEW_GAPS = [1, 3, 7]

TOPICS_PATH: Path = Path("data/topics.json")

_TABLE = "topic_scores"

_session_student_id: str | None = None
_session_day: int | None = None


def set_session(student_id: str | None, day: int | None = None) -> None:
    """Bind the active student/day for grade_answer and the plan_review tool."""
    global _session_student_id, _session_day
    _session_student_id = student_id
    _session_day = int(day) if day is not None else None


def clear_session() -> None:
    """Clear the active grading/planning session."""
    set_session(None, None)


def get_session() -> tuple[str | None, int | None]:
    """Return ``(student_id, day)`` for the active session."""
    return _session_student_id, _session_day


def _load_topics() -> list[str]:
    with TOPICS_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return [str(row["topic"]) for row in data]


def ensure_topic_scores_table(conn: sqlite3.Connection) -> None:
    """Create the topic_scores table if missing."""
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} ("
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
    conn = store_mod._connect()
    ensure_topic_scores_table(conn)
    return conn


def _clip(score: int) -> int:
    return max(0, min(100, int(score)))


def _row_to_state(row: tuple[Any, ...] | None, topic: str) -> dict[str, Any]:
    if row is None:
        return {
            "topic": topic,
            "score": START_SCORE,
            "stage": 0,
            "next_review_day": None,
            "last_seen_day": None,
            "last_stage_day": None,
            "seen": False,
        }
    (
        _student_id,
        topic_name,
        score,
        stage,
        next_review_day,
        last_seen_day,
        last_stage_day,
    ) = row
    return {
        "topic": str(topic_name),
        "score": int(score),
        "stage": int(stage),
        "next_review_day": int(next_review_day),
        "last_seen_day": int(last_seen_day) if last_seen_day is not None else None,
        "last_stage_day": int(last_stage_day) if last_stage_day is not None else None,
        "seen": True,
    }


def get_topic_state(student_id: str, topic: str) -> dict[str, Any]:
    """
    Return score state for one topic.

    Missing rows default to START_SCORE, stage 0, unseen (treated as due).
    """
    with _connect() as conn:
        row = conn.execute(
            f"SELECT student_id, topic, score, stage, next_review_day,"
            f"       last_seen_day, last_stage_day"
            f" FROM {_TABLE} WHERE student_id = ? AND topic = ?",
            (str(student_id), str(topic)),
        ).fetchone()
    return _row_to_state(row, str(topic))


def record_result(
    student_id: str,
    topic: str,
    correct: bool,
    today: int,
) -> dict[str, Any]:
    """
    Update topic score/stage from one graded answer.

    Score moves by CORRECT_DELTA / WRONG_DELTA and is clipped to 0–100.
    Wrong resets stage to 0 and schedules review for tomorrow.
    Correct advances stage at most once per topic per day (max stage 3).
    """
    today = int(today)
    state = get_topic_state(student_id, topic)
    score = int(state["score"])
    stage = int(state["stage"])
    last_stage_day = state["last_stage_day"]

    if correct:
        score = _clip(score + CORRECT_DELTA)
        if last_stage_day != today and stage < 3:
            stage = stage + 1
            last_stage_day = today
        # Stage 0 should not happen after a successful advance; if somehow
        # still 0 (e.g. already at cap path without advance), keep due tomorrow.
        if stage >= 1:
            next_review_day = today + REVIEW_GAPS[stage - 1]
        else:
            next_review_day = today + 1
    else:
        score = _clip(score + WRONG_DELTA)
        stage = 0
        next_review_day = today + 1
        # Allow a same-day recovery correct to advance stage again.
        last_stage_day = None

    with _connect() as conn:
        conn.execute(
            f"INSERT INTO {_TABLE} ("
            "  student_id, topic, score, stage, next_review_day,"
            "  last_seen_day, last_stage_day"
            ") VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(student_id, topic) DO UPDATE SET"
            "  score = excluded.score,"
            "  stage = excluded.stage,"
            "  next_review_day = excluded.next_review_day,"
            "  last_seen_day = excluded.last_seen_day,"
            "  last_stage_day = excluded.last_stage_day",
            (
                str(student_id),
                str(topic),
                int(score),
                int(stage),
                int(next_review_day),
                today,
                last_stage_day,
            ),
        )
        conn.commit()

    return get_topic_state(student_id, topic)


def plan_review(
    student_id: str,
    today: int,
    n: int = 3,
) -> list[dict[str, Any]]:
    """
    Pick up to ``n`` topics for review.

    Order: weak due → never-seen (topics.json order) → other due → not-due.
    Within score buckets, lowest score first; ties broken by topic name.
    """
    if n <= 0:
        return []

    today = int(today)
    topics = _load_topics()
    states = [get_topic_state(student_id, topic) for topic in topics]

    weak_due: list[dict[str, Any]] = []
    due: list[dict[str, Any]] = []
    new: list[dict[str, Any]] = []
    fill: list[dict[str, Any]] = []

    for state in states:
        if not state["seen"]:
            new.append(state)
            continue
        is_due = int(state["next_review_day"]) <= today
        if is_due and int(state["score"]) < WEAK_THRESHOLD:
            weak_due.append(state)
        elif is_due:
            due.append(state)
        else:
            fill.append(state)

    def by_score_then_name(item: dict[str, Any]) -> tuple[int, str]:
        return (int(item["score"]), str(item["topic"]))

    weak_due.sort(key=by_score_then_name)
    due.sort(key=by_score_then_name)
    # never-seen keep data/topics.json order
    fill.sort(key=by_score_then_name)

    # Exploration before non-weak due: avoids locking onto a few due topics
    # while scripted weak topics stay "new" and untested.
    ordered: list[tuple[dict[str, Any], str]] = []
    for item in weak_due:
        ordered.append((item, "weak_due"))
    for item in new:
        ordered.append((item, "new"))
    for item in due:
        ordered.append((item, "due"))
    for item in fill:
        ordered.append((item, "fill"))

    out: list[dict[str, Any]] = []
    for item, reason in ordered[:n]:
        out.append(
            {
                "topic": str(item["topic"]),
                "score": int(item["score"]),
                "stage": int(item["stage"]),
                "reason": reason,
            }
        )
    return out


def knowledge_map(student_id: str) -> list[dict[str, Any]]:
    """Return all topics in topics.json order with score/stage/weak flag."""
    out: list[dict[str, Any]] = []
    for topic in _load_topics():
        state = get_topic_state(student_id, topic)
        score = int(state["score"])
        out.append(
            {
                "topic": topic,
                "score": score,
                "stage": int(state["stage"]),
                "weak": score < WEAK_THRESHOLD,
            }
        )
    return out


def plan_review_tool(n: int = 3) -> list[dict[str, Any]] | dict[str, str]:
    """
    Tool wrapper: plan_review for the active session (args: n only).

    Writes a trace line with kind ``plan_review`` (not ``llm``).
    """
    student_id, day = get_session()
    if student_id is None or day is None:
        return {"error": "No active session for plan_review."}

    items = plan_review(student_id, int(day), n=int(n))
    trace.log(
        run_id=f"plan_{student_id}",
        step="plan_review",
        kind="plan_review",
        data={
            "student_id": student_id,
            "day": int(day),
            "n": int(n),
            "topics": items,
        },
    )
    return items
