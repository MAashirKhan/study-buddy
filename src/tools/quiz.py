"""Quiz bank tools: serve MCQs and grade answers in code (never via LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

QUIZ_BANK_PATH: Path = Path("data/quiz_bank.json")

_bank: list[dict[str, Any]] | None = None


def set_bank_path(path: Path | str | None = None) -> None:
    """Point the loader at another quiz bank file (used by tests)."""
    global QUIZ_BANK_PATH, _bank
    if path is not None:
        QUIZ_BANK_PATH = Path(path)
    _bank = None


def set_bank(bank: list[dict[str, Any]] | None) -> None:
    """Inject a quiz bank in memory (used by tests; skips disk)."""
    global _bank
    _bank = bank


def reset() -> None:
    """Clear cached bank state."""
    global _bank
    _bank = None


def _load_bank() -> list[dict[str, Any]]:
    global _bank
    if _bank is not None:
        return _bank
    with QUIZ_BANK_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of questions in {QUIZ_BANK_PATH}")
    _bank = data
    return _bank


def _allowed_page_keys(chunks: list[dict[str, Any]]) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for chunk in chunks:
        keys.add((str(chunk["pdf"]), int(chunk["page"])))
    return keys


def validate_quiz_item(
    item: Any,
    chunks: list[dict[str, Any]],
) -> str | None:
    """
    Return an error reason if ``item`` is invalid for the given source chunks.
    Returns None when the item is valid.
    """
    if not isinstance(item, dict):
        return "not a dict"

    question = item.get("question")
    if not isinstance(question, str) or not question.strip():
        return "missing or empty question"

    options = item.get("options")
    if not isinstance(options, list):
        return "options must be a list"
    if len(options) != 4:
        return f"only {len(options)} options"
    if not all(isinstance(o, str) and o.strip() for o in options):
        return "options must be non-empty strings"
    if len({o.strip() for o in options}) != 4:
        return "duplicate options"

    correct_idx = item.get("correct_idx")
    if type(correct_idx) is not int or not (0 <= correct_idx <= 3):
        return "correct_idx out of range"

    pdf = item.get("pdf")
    page = item.get("page")
    if not isinstance(pdf, str) or not pdf.strip():
        return "missing pdf"
    if type(page) is not int:
        return "page must be an int"

    allowed = _allowed_page_keys(chunks)
    if (pdf, page) not in allowed:
        return f"wrong page {page} not in given chunks"

    explanation = item.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        return "missing or empty explanation"

    return None


def _topics(bank: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for item in bank:
        topic = item.get("topic")
        if isinstance(topic, str) and topic not in seen:
            seen.append(topic)
    return seen


def _public_question(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "topic": item["topic"],
        "question": item["question"],
        "options": list(item["options"]),
    }


def make_quiz(topic: str, exclude_ids: list[str] = []) -> dict[str, Any]:
    """
    Return one quiz question for ``topic`` without the answer.
    Omits ``correct_idx`` and ``explanation``.
    """
    bank = _load_bank()
    valid_topics = _topics(bank)
    if topic not in valid_topics:
        return {
            "error": f"Unknown topic {topic!r}.",
            "valid_topics": valid_topics,
        }

    excluded = set(exclude_ids)

    candidates = [
        item
        for item in bank
        if item.get("topic") == topic and item.get("id") not in excluded
    ]
    if not candidates:
        return {
            "error": f"All questions for topic {topic!r} are excluded.",
        }

    return _public_question(candidates[0])


def grade_answer(qid: str, chosen_idx: int) -> dict[str, Any]:
    """
    Grade a quiz answer by code (never by LLM).
    Returns correctness plus the ground-truth fields from the bank.

    When a planner session is bound, also updates topic scores via
    ``record_result`` (the only path that may change scores).
    """
    if type(chosen_idx) is not int or not (0 <= chosen_idx <= 3):
        return {
            "error": "chosen_idx must be an integer in 0-3.",
            "qid": qid,
            "chosen_idx": chosen_idx,
        }

    bank = _load_bank()
    item: dict[str, Any] | None = None
    for entry in bank:
        if entry.get("id") == qid:
            item = entry
            break

    if item is None:
        return {
            "error": f"Unknown qid {qid!r}.",
            "qid": qid,
        }

    correct_idx = int(item["correct_idx"])
    correct = chosen_idx == correct_idx
    result = {
        "qid": qid,
        "topic": item["topic"],
        "correct": correct,
        "correct_idx": correct_idx,
        "explanation": item["explanation"],
        "pdf": item["pdf"],
        "page": item["page"],
    }

    # Scores are measurement for every harness; only planner-enabled
    # harnesses read them. Session ids come from bind, never from the LLM.
    from src.planner import get_session, record_result

    student_id, today = get_session()
    if student_id is not None and today is not None:
        record_result(student_id, str(item["topic"]), bool(correct), int(today))

    return result
