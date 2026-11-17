"""Consolidate a tutoring session into long-term memory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src import trace
from src.llm import llm
from src.memory.store import save

TOPICS_PATH: Path = Path("data/topics.json")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_BLOCK = re.compile(
    r"```(?:json)?\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_QUIZ_RESULT = re.compile(
    r"Quiz result:\s*topic=(.+?),\s*correct=(True|False)\b",
    re.IGNORECASE,
)

_VALID_TYPES = frozenset({"episodic", "semantic"})


def strip_llm_json(text: str) -> str:
    """Remove ``<think>`` blocks and markdown code fences before JSON parse."""
    cleaned = _THINK_BLOCK.sub("", text or "").strip()
    match = _FENCE_BLOCK.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _load_topics() -> set[str]:
    with TOPICS_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(row["topic"]) for row in data}


def _validate_item(
    item: Any,
    valid_topics: set[str],
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    mtype = item.get("type")
    topic = item.get("topic")
    text = item.get("text")
    importance = item.get("importance")
    if mtype not in _VALID_TYPES:
        return None
    if not isinstance(topic, str):
        return None
    if topic != "general" and topic not in valid_topics:
        return None
    if not isinstance(text, str) or not text.strip():
        return None
    if isinstance(importance, bool) or not isinstance(importance, (int, float)):
        return None
    if importance < 0 or importance > 10:
        return None
    return {
        "type": str(mtype),
        "topic": topic,
        "text": text.strip(),
        "importance": float(importance),
    }


def _wrong_topics_from_messages(
    session_messages: list[dict[str, str]],
) -> list[str]:
    topics: list[str] = []
    for msg in session_messages:
        content = msg.get("content") or ""
        for match in _QUIZ_RESULT.finditer(content):
            topic = match.group(1).strip()
            correct = match.group(2).lower() == "true"
            if not correct and topic:
                topics.append(topic)
    return topics


def _session_results_from_messages(
    session_messages: list[dict[str, str]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for msg in session_messages:
        content = msg.get("content") or ""
        for match in _QUIZ_RESULT.finditer(content):
            results.append(
                {
                    "topic": match.group(1).strip(),
                    "correct": match.group(2).lower() == "true",
                }
            )
    return results


def _outcome_for_topic(
    topic: str,
    session_results: list[dict[str, Any]],
) -> str:
    """
    Derive outcome from today's quiz results (no LLM).

    wrong if any answer for the topic was wrong; correct if all were correct;
    otherwise neutral (including topics with no answers today).
    """
    answers = [
        bool(row["correct"])
        for row in session_results
        if str(row["topic"]) == topic
    ]
    if not answers:
        return "neutral"
    if any(not c for c in answers):
        return "wrong"
    return "correct"


def consolidate(
    student_id: str,
    session_messages: list[dict[str, str]],
    today: int,
) -> list[dict[str, Any]]:
    """
    Write long-term memories for ``student_id`` from one session.

    Always saves one episodic record per wrong quiz answer (no LLM required).
    Also asks ``llm()`` for JSON memories; invalid items are dropped and counted
    in a trace line.
    """
    valid_topics = _load_topics()
    session_results = _session_results_from_messages(session_messages)
    saved: list[dict[str, Any]] = []

    for topic in _wrong_topics_from_messages(session_messages):
        rec = save(
            {
                "student_id": student_id,
                "type": "episodic",
                "topic": topic if topic in valid_topics else "general",
                "text": f"Day {today}: answered {topic} wrong",
                "importance": 7,
                "created_day": today,
                "last_used_day": today,
                "count": 0,
                "outcome": "wrong",
            }
        )
        saved.append(rec)

    transcript = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in session_messages
    )
    prompt = (
        "Extract long-term tutor memories from this session. "
        "Keep ONLY quiz mistakes, weak topics, or strong topics. "
        "Nothing else.\n"
        "Reply with strict JSON only: a list of objects with keys "
        'type ("episodic" or "semantic"), topic, text, importance (0-10).\n'
        f"Allowed topics: {sorted(valid_topics)} or \"general\".\n\n"
        f"Session:\n{transcript}"
    )
    raw = llm(
        [{"role": "user", "content": prompt}],
        run_id=f"memory_{student_id}",
    )
    cleaned = strip_llm_json(raw)
    dropped = 0
    items: list[Any] = []
    try:
        parsed = json.loads(cleaned) if cleaned else []
        if isinstance(parsed, list):
            items = parsed
        else:
            dropped += 1
    except json.JSONDecodeError:
        dropped += 1

    for item in items:
        valid = _validate_item(item, valid_topics)
        if valid is None:
            dropped += 1
            continue
        rec = save(
            {
                "student_id": student_id,
                "type": valid["type"],
                "topic": valid["topic"],
                "text": valid["text"],
                "importance": valid["importance"],
                "created_day": today,
                "last_used_day": today,
                "count": 0,
                "outcome": _outcome_for_topic(valid["topic"], session_results),
            }
        )
        saved.append(rec)

    trace.log(
        run_id=f"memory_{student_id}",
        step="consolidate",
        kind="memory",
        data={
            "student_id": student_id,
            "day": today,
            "dropped_invalid": dropped,
            "saved": len(saved),
        },
    )
    return saved
