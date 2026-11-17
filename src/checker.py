"""Code-only reply checker for H5 (no LLM judge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harness.base import parse_pages

# Calibrated on rag_eval top-1 scores (min ≈ 0.42) vs off-topic (max ≈ 0.18).
MIN_RETRIEVAL_SCORE: float = 0.30
NOT_FOUND: str = "Not found in the notes."
TOPICS_PATH: Path = Path("data/topics.json")


def _ok() -> dict[str, Any]:
    return {"ok": True, "label": None, "what": "", "why": "", "fix": ""}


def _fail(label: str, what: str, why: str, fix: str) -> dict[str, Any]:
    return {"ok": False, "label": label, "what": what, "why": why, "fix": fix}


def _load_topics(topics_path: Path | None = None) -> list[str]:
    path = topics_path if topics_path is not None else TOPICS_PATH
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return [str(row["topic"]) for row in data]


def _is_not_found(reply: str) -> bool:
    """True when the reply body is exactly the not-found phrase."""
    if not reply or not str(reply).strip():
        return False
    lines = [ln.strip() for ln in str(reply).strip().splitlines() if ln.strip()]
    body = [ln for ln in lines if not ln.lower().startswith("sources:")]
    if not body:
        return False
    return body[0] == NOT_FOUND and len(body) == 1


def _retrieved_set(
    retrieved: list[dict[str, Any]] | set[tuple[str, int]] | None,
) -> set[tuple[str, int]]:
    if not retrieved:
        return set()
    if isinstance(retrieved, set):
        return {(str(pdf), int(page)) for pdf, page in retrieved}
    out: set[tuple[str, int]] = set()
    for item in retrieved:
        out.add((str(item["pdf"]), int(item["page"])))
    return out


def _check_answer(
    reply: str,
    retrieved: list[dict[str, Any]] | set[tuple[str, int]] | None,
    best_score: float,
) -> dict[str, Any]:
    pages = _retrieved_set(retrieved)
    for cited in parse_pages(reply):
        key = (str(cited["pdf"]), int(cited["page"]))
        if key not in pages:
            return _fail(
                "uncited_source",
                "Cited a page that was not retrieved this turn.",
                "Answers may only cite pages returned by search_notes.",
                "Cite only pages from the observations, or say "
                f'"{NOT_FOUND}".',
            )

    if float(best_score) < MIN_RETRIEVAL_SCORE and not _is_not_found(reply):
        return _fail(
            "low_evidence",
            "Best retrieval score this turn is below the evidence threshold.",
            f"Score {float(best_score):.4f} < MIN_RETRIEVAL_SCORE "
            f"{MIN_RETRIEVAL_SCORE}.",
            f'Reply with "{NOT_FOUND}" when evidence is weak, or search again '
            "for a better match.",
        )
    return _ok()


def _check_plan(reply: str, topics_path: Path | None = None) -> dict[str, Any]:
    valid = _load_topics(topics_path)
    lookup = {t.lower(): t for t in valid}

    topic_lines = [
        ln.strip()
        for ln in str(reply).splitlines()
        if ln.strip().lower().startswith("topics:")
    ]
    if len(topic_lines) != 1:
        return _fail(
            "bad_topics_line",
            "Plan reply must contain exactly one Topics: line.",
            f"Found {len(topic_lines)} Topics: line(s).",
            "Reply with one line: Topics: a; b; c (1–3 known topics).",
        )

    rest = topic_lines[0].split(":", 1)[1].strip()
    parts = [p.strip() for p in rest.split(";") if p.strip()]
    if not (1 <= len(parts) <= 3):
        return _fail(
            "bad_topics_line",
            "Topics line must list between 1 and 3 topics.",
            f"Found {len(parts)} topic(s).",
            "Reply with one line: Topics: a; b; c (1–3 known topics).",
        )

    for part in parts:
        if part.lower() not in lookup:
            return _fail(
                "bad_topics_line",
                f"Unknown topic {part!r} on the Topics line.",
                "Every topic must match an entry in data/topics.json.",
                "Use only topic names from the provided list.",
            )
    return _ok()


def check(
    reply: str,
    *,
    reply_type: str,
    retrieved: list[dict[str, Any]] | set[tuple[str, int]] | None = None,
    best_score: float = 0.0,
    topics_path: Path | None = None,
) -> dict[str, Any]:
    """
    Validate a harness reply.

    ``reply_type`` must come from the caller (plan / answer / other), never
    inferred from the reply text. ``other`` is always ok (not checked).
    """
    kind = str(reply_type).strip().lower()
    if kind == "other":
        return _ok()
    if kind == "answer":
        return _check_answer(reply, retrieved, best_score)
    if kind == "plan":
        return _check_plan(reply, topics_path=topics_path)
    raise ValueError(
        f"Unknown reply_type {reply_type!r}; expected plan, answer, or other"
    )
