"""Unit tests for quiz tools and bank validation (no LLM)."""

from __future__ import annotations

import json

import pytest

from src.tools import quiz as quiz_mod
from src.tools.quiz import grade_answer, make_quiz, validate_quiz_item


FAKE_BANK = [
    {
        "id": "lora_01",
        "topic": "LoRA and PEFT",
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
    {
        "id": "lora_02",
        "topic": "LoRA and PEFT",
        "question": "LoRA updates are what rank?",
        "options": ["Full", "Low", "Zero", "Infinite"],
        "correct_idx": 1,
        "pdf": "LoRA_addendum.pdf",
        "page": 3,
        "explanation": "LoRA uses low-rank matrices.",
    },
    {
        "id": "bpe_01",
        "topic": "BPE tokenization",
        "question": "BPE merges which units?",
        "options": ["Bytes/chars", "Whole docs", "GPUs", "Layers"],
        "correct_idx": 0,
        "pdf": "bpe_one_pager.pdf",
        "page": 1,
        "explanation": "BPE iteratively merges frequent symbol pairs.",
    },
]


@pytest.fixture(autouse=True)
def _fake_bank() -> None:
    quiz_mod.reset()
    quiz_mod.set_bank(FAKE_BANK)
    try:
        yield
    finally:
        quiz_mod.reset()


def test_make_quiz_hides_answer() -> None:
    result = make_quiz("LoRA and PEFT")
    assert "error" not in result
    assert result["id"] == "lora_01"
    assert result["topic"] == "LoRA and PEFT"
    assert "question" in result
    assert len(result["options"]) == 4
    assert "correct_idx" not in result
    assert "explanation" not in result


def test_make_quiz_respects_exclude_ids() -> None:
    result = make_quiz("LoRA and PEFT", exclude_ids=["lora_01"])
    assert result["id"] == "lora_02"


def test_make_quiz_unknown_topic() -> None:
    result = make_quiz("Not a real topic")
    assert "error" in result
    assert "LoRA and PEFT" in result["valid_topics"]
    assert "BPE tokenization" in result["valid_topics"]


def test_make_quiz_all_excluded() -> None:
    result = make_quiz(
        "LoRA and PEFT",
        exclude_ids=["lora_01", "lora_02"],
    )
    assert "error" in result
    assert "excluded" in result["error"].lower()


def test_grade_answer_correct() -> None:
    result = grade_answer("lora_01", 0)
    assert result["correct"] is True
    assert result["qid"] == "lora_01"
    assert result["topic"] == "LoRA and PEFT"
    assert result["correct_idx"] == 0
    assert "explanation" in result
    assert result["pdf"] == "LoRA_addendum.pdf"
    assert result["page"] == 2


def test_grade_answer_wrong() -> None:
    result = grade_answer("lora_01", 2)
    assert result["correct"] is False
    assert result["correct_idx"] == 0


def test_grade_answer_unknown_qid() -> None:
    result = grade_answer("missing_99", 0)
    assert "error" in result


def test_grade_answer_invalid_chosen_idx() -> None:
    assert "error" in grade_answer("lora_01", -1)
    assert "error" in grade_answer("lora_01", 4)


def test_validate_rejects_three_options() -> None:
    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    item = {
        "question": "Q?",
        "options": ["a", "b", "c"],
        "correct_idx": 0,
        "pdf": "LoRA_addendum.pdf",
        "page": 2,
        "explanation": "because",
    }
    assert validate_quiz_item(item, chunks) == "only 3 options"


def test_validate_rejects_duplicate_options() -> None:
    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    item = {
        "question": "Q?",
        "options": ["same", "same", "c", "d"],
        "correct_idx": 2,
        "pdf": "LoRA_addendum.pdf",
        "page": 2,
        "explanation": "because",
    }
    assert validate_quiz_item(item, chunks) == "duplicate options"


def test_validate_rejects_wrong_page() -> None:
    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    item = {
        "question": "Q?",
        "options": ["a", "b", "c", "d"],
        "correct_idx": 1,
        "pdf": "LoRA_addendum.pdf",
        "page": 99,
        "explanation": "because",
    }
    assert (
        validate_quiz_item(item, chunks)
        == "wrong page 99 not in given chunks"
    )


def test_validate_rejects_correct_idx_out_of_range() -> None:
    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    item = {
        "question": "Q?",
        "options": ["a", "b", "c", "d"],
        "correct_idx": 4,
        "pdf": "LoRA_addendum.pdf",
        "page": 2,
        "explanation": "because",
    }
    assert validate_quiz_item(item, chunks) == "correct_idx out of range"


def test_validate_accepts_good_item() -> None:
    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    item = {
        "question": "Q?",
        "options": ["a", "b", "c", "d"],
        "correct_idx": 1,
        "pdf": "LoRA_addendum.pdf",
        "page": 2,
        "explanation": "because",
    }
    assert validate_quiz_item(item, chunks) is None


def test_tools_registered() -> None:
    from src.tools.registry import TOOLS

    assert "make_quiz" in TOOLS
    assert "grade_answer" in TOOLS
    assert TOOLS["make_quiz"]["args"]["topic"] == "str"
    assert TOOLS["make_quiz"]["args"]["exclude_ids"] == "list"
    assert TOOLS["grade_answer"]["args"]["qid"] == "str"
    assert TOOLS["grade_answer"]["args"]["chosen_idx"] == "int"


def _mcq(
    question: str,
    *,
    pdf: str = "LoRA_addendum.pdf",
    page: int = 2,
) -> dict:
    return {
        "question": question,
        "options": ["a", "b", "c", "d"],
        "correct_idx": 0,
        "pdf": pdf,
        "page": page,
        "explanation": "because",
    }


def test_parse_reports_json_truncated() -> None:
    from experiments.build_quiz_bank import parse_quiz_response

    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    valid, reasons = parse_quiz_response(
        '[{"question": "Q?", "options": ["a", "b", "c", "d"',
        chunks,
        "LoRA and PEFT",
    )
    assert valid == []
    assert reasons == ["JSON truncated"]


def test_parse_reports_item_drop_reasons() -> None:
    from experiments.build_quiz_bank import parse_quiz_response

    chunks = [{"pdf": "LoRA_addendum.pdf", "page": 2, "text": "x"}]
    payload = [
        {
            "question": "bad opts",
            "options": ["a", "b", "c"],
            "correct_idx": 0,
            "pdf": "LoRA_addendum.pdf",
            "page": 2,
            "explanation": "x",
        },
        {
            "question": "bad page",
            "options": ["a", "b", "c", "d"],
            "correct_idx": 0,
            "pdf": "LoRA_addendum.pdf",
            "page": 7,
            "explanation": "x",
        },
        _mcq("good"),
    ]
    valid, reasons = parse_quiz_response(
        json.dumps(payload),
        chunks,
        "LoRA and PEFT",
    )
    assert len(valid) == 1
    assert valid[0]["question"] == "good"
    assert "only 3 options" in reasons
    assert "wrong page 7 not in given chunks" in reasons


def test_pick_best_attempt_keeps_larger() -> None:
    from experiments.build_quiz_bank import pick_best_attempt

    first = [_mcq("a"), _mcq("b")]
    second = [_mcq("c"), _mcq("d"), _mcq("e")]
    assert pick_best_attempt(first, second) == second
    assert pick_best_attempt(second, first) == second


def test_pick_best_attempt_prefers_first_on_tie() -> None:
    from experiments.build_quiz_bank import pick_best_attempt

    first = [_mcq("a"), _mcq("b")]
    second = [_mcq("c"), _mcq("d")]
    assert pick_best_attempt(first, second) == first


def test_merge_bank_by_topics_replaces_only_selected() -> None:
    from experiments.build_quiz_bank import (
        assign_question_ids,
        merge_bank_by_topics,
    )

    existing = [
        {
            "id": "bpe_01",
            "topic": "BPE tokenization",
            "question": "old bpe",
            "options": ["a", "b", "c", "d"],
            "correct_idx": 0,
            "pdf": "bpe_one_pager.pdf",
            "page": 1,
            "explanation": "x",
        },
        {
            "id": "lora_01",
            "topic": "LoRA and PEFT",
            "question": "old lora",
            "options": ["a", "b", "c", "d"],
            "correct_idx": 0,
            "pdf": "LoRA_addendum.pdf",
            "page": 2,
            "explanation": "x",
        },
    ]
    rebuilt = assign_question_ids(
        "LoRA and PEFT",
        [_mcq("new lora 1"), _mcq("new lora 2")],
    )
    merged = merge_bank_by_topics(
        existing,
        rebuilt,
        {"LoRA and PEFT"},
        ["BPE tokenization", "LoRA and PEFT"],
    )
    assert [q["topic"] for q in merged] == [
        "BPE tokenization",
        "LoRA and PEFT",
        "LoRA and PEFT",
    ]
    assert merged[0]["question"] == "old bpe"
    assert merged[1]["question"] == "new lora 1"
    assert merged[2]["question"] == "new lora 2"
    assert merged[1]["id"] == "lora_01"
