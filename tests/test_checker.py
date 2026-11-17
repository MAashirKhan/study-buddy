"""Unit tests for the code-only H5 reply checker."""

from __future__ import annotations

from src.checker import MIN_RETRIEVAL_SCORE, check


def test_uncited_source_fails_and_retrieved_ok() -> None:
    retrieved = [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    bad = check(
        "LoRA uses low-rank updates.\nSources: other.pdf p9",
        reply_type="answer",
        retrieved=retrieved,
        best_score=0.9,
    )
    assert bad["ok"] is False
    assert bad["label"] == "uncited_source"
    assert bad["what"]
    assert bad["why"]
    assert bad["fix"]

    good = check(
        "LoRA uses low-rank updates.\nSources: LoRA_addendum.pdf p4",
        reply_type="answer",
        retrieved=retrieved,
        best_score=0.9,
    )
    assert good == {
        "ok": True,
        "label": None,
        "what": "",
        "why": "",
        "fix": "",
    }


def test_low_evidence_fails_unless_not_found() -> None:
    low = MIN_RETRIEVAL_SCORE - 0.01
    bad = check(
        "Some confident answer.\nSources: LoRA_addendum.pdf p4",
        reply_type="answer",
        retrieved=[{"pdf": "LoRA_addendum.pdf", "page": 4}],
        best_score=low,
    )
    assert bad["ok"] is False
    assert bad["label"] == "low_evidence"

    ok_not_found = check(
        "Not found in the notes.",
        reply_type="answer",
        retrieved=[{"pdf": "LoRA_addendum.pdf", "page": 4}],
        best_score=low,
    )
    assert ok_not_found["ok"] is True


def test_no_search_this_turn_is_low_evidence() -> None:
    # No search → best_score 0; a real answer (no Sources cite) is low_evidence.
    result = check(
        "An answer with no retrieval.",
        reply_type="answer",
        retrieved=[],
        best_score=0.0,
    )
    assert result["ok"] is False
    assert result["label"] == "low_evidence"


def test_bad_topics_line_and_valid_plan_with_sources() -> None:
    unknown = check(
        "Topics: Not A Real Topic",
        reply_type="plan",
    )
    assert unknown["ok"] is False
    assert unknown["label"] == "bad_topics_line"

    too_many = check(
        "Topics: LoRA and PEFT; Agent memory; BPE tokenization; Pretraining",
        reply_type="plan",
    )
    assert too_many["ok"] is False
    assert too_many["label"] == "bad_topics_line"

    missing = check("I will plan later.", reply_type="plan")
    assert missing["ok"] is False
    assert missing["label"] == "bad_topics_line"

    valid = check(
        "Topics: LoRA and PEFT; Agent memory; BPE tokenization\n"
        "Sources: Not found in the notes.",
        reply_type="plan",
    )
    assert valid["ok"] is True
    assert valid["label"] is None


def test_other_replies_never_checked() -> None:
    result = check(
        "Topics: Not A Real Topic\nSources: invented.pdf p99",
        reply_type="other",
        retrieved=[],
        best_score=0.0,
    )
    assert result["ok"] is True
    assert result["label"] is None
