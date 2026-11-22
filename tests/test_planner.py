"""Unit tests for topic scores and the review planner (no LLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.harness.h4 import H4ToolLoopMemory
from src.memory import store as store_mod
from src.planner import (
    START_SCORE,
    WEAK_THRESHOLD,
    clear_session,
    get_topic_state,
    knowledge_map,
    plan_review,
    record_result,
    set_session,
)
from src.tools import quiz as quiz_mod
from src.tools.quiz import grade_answer
from src.tools.registry import TOOLS


TOPIC = "LoRA and PEFT"
OTHER = "Agent memory"
NEWISH = "BPE tokenization"

FAKE_BANK = [
    {
        "id": "lora_01",
        "topic": TOPIC,
        "question": "What does LoRA freeze?",
        "options": [
            "Base weights",
            "Only biases",
            "The optimizer",
            "Token embeddings only",
        ],
        "correct_idx": 0,
        "pdf": "LoRA_addendum.pdf",
        "page": 2,
        "explanation": "LoRA freezes pretrained weights and trains low-rank adapters.",
    },
]


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "memory.sqlite"
    store_mod.set_db_path(db)
    monkeypatch.setattr("src.planner.TOPICS_PATH", Path("data/topics.json"))
    quiz_mod.set_bank(FAKE_BANK)
    clear_session()
    try:
        yield
    finally:
        clear_session()
        quiz_mod.reset()
        store_mod.set_db_path(Path("data/memory.sqlite"))


def test_wrong_then_correct_and_clip() -> None:
    state = record_result("ali", TOPIC, correct=False, today=1)
    assert state["score"] == START_SCORE - 15  # 35
    state = record_result("ali", TOPIC, correct=True, today=1)
    assert state["score"] == 45

    # Clip at 0.
    for _ in range(10):
        record_result("ali", TOPIC, correct=False, today=2)
    assert get_topic_state("ali", TOPIC)["score"] == 0

    # Clip at 100.
    store_mod.reset("ali")
    for _ in range(20):
        record_result("sara", TOPIC, correct=True, today=1)
    # Same-day stage advances once, but score still moves every time.
    assert get_topic_state("sara", TOPIC)["score"] == 100


def test_two_correct_same_day_advance_stage_once() -> None:
    a = record_result("ali", TOPIC, correct=True, today=1)
    assert a["stage"] == 1
    assert a["last_stage_day"] == 1
    b = record_result("ali", TOPIC, correct=True, today=1)
    assert b["stage"] == 1
    assert b["score"] == START_SCORE + 20
    # Next day can advance again.
    c = record_result("ali", TOPIC, correct=True, today=2)
    assert c["stage"] == 2


def test_wrong_resets_stage_due_tomorrow() -> None:
    record_result("ali", TOPIC, correct=True, today=1)
    record_result("ali", TOPIC, correct=True, today=2)
    assert get_topic_state("ali", TOPIC)["stage"] == 2
    state = record_result("ali", TOPIC, correct=False, today=5)
    assert state["stage"] == 0
    assert state["next_review_day"] == 6


def test_stage_gaps_next_review_day() -> None:
    d1 = record_result("ali", TOPIC, correct=True, today=1)
    assert d1["stage"] == 1
    assert d1["next_review_day"] == 2  # 1 + REVIEW_GAPS[0]
    d2 = record_result("ali", TOPIC, correct=True, today=2)
    assert d2["stage"] == 2
    assert d2["next_review_day"] == 5  # 2 + 3
    d5 = record_result("ali", TOPIC, correct=True, today=5)
    assert d5["stage"] == 3
    assert d5["next_review_day"] == 12  # 5 + 7


def test_plan_review_priority_and_deterministic() -> None:
    topics = json.loads(Path("data/topics.json").read_text(encoding="utf-8"))
    topic_names = [row["topic"] for row in topics]
    assert NEWISH in topic_names

    # Weak due: score 35, due today.
    record_result("ali", TOPIC, correct=False, today=1)
    # Not-due strong topic: raise score and push review into the future.
    record_result("ali", OTHER, correct=True, today=1)
    # OTHER is stage 1, next_review_day=2. Correct on day 2 → next=5 (fill on day 2).
    record_result("ali", OTHER, correct=True, today=2)

    today = 2
    # TOPIC wrong on day 1 → next_review=2, score=35 → weak_due on day 2.
    # NEWISH never seen → new (before fill).
    # OTHER next_review=5 → fill on day 2.

    planned = plan_review("ali", today=today, n=3)
    assert len(planned) == 3
    assert planned[0]["topic"] == TOPIC
    assert planned[0]["reason"] == "weak_due"
    assert planned[0]["score"] == 35
    # Next should be a new topic (topics.json order), not the not-due OTHER.
    assert planned[1]["reason"] == "new"
    assert planned[1]["topic"] == topic_names[0]
    assert planned[2]["reason"] == "new"

    # weak_due → new → fill (no non-weak due in this setup).
    reasons = [p["reason"] for p in plan_review("ali", today=today, n=9)]
    assert reasons.index("weak_due") < reasons.index("new")
    assert "fill" in reasons
    assert reasons.index("new") < reasons.index("fill")

    # Deterministic across calls.
    assert plan_review("ali", today=today, n=3) == planned


def test_plan_review_new_before_nonweak_due_weak_still_first() -> None:
    """Never-seen ranks above due with score >= WEAK_THRESHOLD; weak_due first."""
    # Weak due tomorrow: wrong on day 1 → score 35, next_review=2.
    record_result("ali", TOPIC, correct=False, today=1)
    # Non-weak due tomorrow: one correct → score 60 (>= WEAK_THRESHOLD), next_review=2.
    record_result("ali", OTHER, correct=True, today=1)
    assert get_topic_state("ali", OTHER)["score"] >= WEAK_THRESHOLD
    assert get_topic_state("ali", OTHER)["next_review_day"] == 2

    today = 2
    planned = plan_review("ali", today=today, n=9)
    assert planned[0]["topic"] == TOPIC
    assert planned[0]["reason"] == "weak_due"

    reasons = [p["reason"] for p in planned]
    assert "new" in reasons and "due" in reasons
    assert reasons.index("new") < reasons.index("due")

    due_row = next(p for p in planned if p["reason"] == "due")
    assert due_row["topic"] == OTHER
    assert due_row["score"] >= WEAK_THRESHOLD

    new_row = next(p for p in planned if p["reason"] == "new")
    assert new_row["topic"] == NEWISH  # first never-seen in topics.json


def test_knowledge_map_all_nine_with_weak_flags() -> None:
    record_result("ali", TOPIC, correct=False, today=1)
    km = knowledge_map("ali")
    topics = json.loads(Path("data/topics.json").read_text(encoding="utf-8"))
    assert len(km) == 9
    assert [row["topic"] for row in km] == [row["topic"] for row in topics]
    by_topic = {row["topic"]: row for row in km}
    assert by_topic[TOPIC]["score"] == 35
    assert by_topic[TOPIC]["weak"] is True
    assert by_topic[TOPIC]["stage"] == 0
    # Unseen default is START_SCORE, not weak (50 < 50 is False).
    assert by_topic[NEWISH]["score"] == START_SCORE
    assert by_topic[NEWISH]["weak"] is False
    assert by_topic[NEWISH]["stage"] == 0


def test_plan_review_tool_registry_gated_by_planner_flag() -> None:
    assert "plan_review" not in TOOLS
    h_off = H4ToolLoopMemory(planner=False)
    assert "plan_review" not in h_off.tools
    assert "plan_review" not in TOOLS

    h_on = H4ToolLoopMemory(planner=True)
    assert "plan_review" in h_on.tools
    assert h_on.tools["plan_review"]["args"] == {"n": "int"}
    # Base catalog stays clean; other instances are unaffected.
    assert "plan_review" not in TOOLS
    assert "plan_review" not in h_off.tools

    H4ToolLoopMemory(planner=False)
    assert "plan_review" in h_on.tools


def test_grade_answer_updates_score_nothing_else_does() -> None:
    set_session("ali", 1)
    before = get_topic_state("ali", TOPIC)
    assert before["seen"] is False
    assert before["score"] == START_SCORE

    graded = grade_answer("lora_01", 0)
    assert graded["correct"] is True
    after = get_topic_state("ali", TOPIC)
    assert after["score"] == START_SCORE + 10
    assert after["seen"] is True

    # Wrong path also updates.
    grade_answer("lora_01", 2)
    assert get_topic_state("ali", TOPIC)["score"] == START_SCORE + 10 - 15

    # No set_score / record_result tool for the LLM.
    assert "record_result" not in TOOLS
    assert "set_score" not in TOOLS

    # plan_review reads scores but does not change them.
    h = H4ToolLoopMemory(planner=True)
    score_before = get_topic_state("ali", TOPIC)["score"]
    h.tools["plan_review"]["fn"](n=3)
    assert get_topic_state("ali", TOPIC)["score"] == score_before
