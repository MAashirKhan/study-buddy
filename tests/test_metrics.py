"""Unit tests for offline metrics (hand-written JSONL fixtures only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from src.metrics import (
    DuplicateRunError,
    build_execution_report,
    compute_run_metrics,
    load_runs,
    run_metrics,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _day(
    *,
    day: int,
    run_id: str,
    harness: str,
    round1: list[str],
    weak_at_start: list[str],
    snapshot_weak: list[str] | None = None,
    content: list[dict[str, Any]] | None = None,
    format_failures: int = 0,
    llm_calls: int = 0,
    memory_size: int = 0,
    host: str = "test-host",
    ablation: str = "base",
    student: str = "ali",
    seed: int = 1,
) -> dict[str, Any]:
    return {
        "day": day,
        "student_id": student,
        "student_name": student.title(),
        "host": host,
        "run_id": run_id,
        "harness": harness,
        "ablation": ablation,
        "seed": seed,
        "topic_order": [],
        "round1_topics": round1,
        "round2_topics": [],
        "weak_topics_at_start": weak_at_start,
        "quiz_results": [],
        "content_results": content or [],
        "format_failures": format_failures,
        "llm_calls": llm_calls,
        "tokens": 0,
        "memory_size": memory_size,
        "snapshot": {"day": day, "name": student.title(), "weak": snapshot_weak or [], "reviews": {}},
    }


def _llm_trace(
    *,
    run_id: str,
    cache_hit: bool,
    total_tokens: int = 10,
    kind: str = "llm",
) -> dict[str, Any]:
    return {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": run_id,
        "step": "completion",
        "kind": kind,
        "data": {"cache_hit": cache_hit, "model": "test"},
        "tokens": {
            "prompt_tokens": total_tokens,
            "completion_tokens": 0,
            "total_tokens": total_tokens,
        },
    }


def test_cost_counts_all_llm_lines_including_cache_hits(tmp_path: Path) -> None:
    run_id = "h0_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h0",
            round1=["A", "B", "C"],
            weak_at_start=["A"],
            llm_calls=3,  # all llm lines (hit + misses)
        )
    ]
    traces = [
        _llm_trace(run_id=run_id, cache_hit=False, total_tokens=5),
        _llm_trace(run_id=run_id, cache_hit=True, total_tokens=99),
        {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "run_id": run_id,
            "step": "plan_exec",
            "kind": "plan_exec",
            "data": {"invalid_steps": 0, "invalid_reasons": []},
            "tokens": {"total_tokens": 500},  # must not count
        },
        _llm_trace(run_id=run_id, cache_hit=False, total_tokens=7),
    ]
    row = compute_run_metrics(run_id, days, traces)
    assert row["llm_calls_trace"] == 3
    assert row["calls_per_day"] == 3.0
    assert row["tokens_per_day"] == 111.0  # 5+99+7
    assert row["api_calls_per_day"] == 2.0  # cache_hit false only
    assert row["llm_calls_dayline"] == 3
    assert row["llm_calls_mismatch"] is False


def test_weak_topic_focus_excludes_day1(tmp_path: Path) -> None:
    run_id = "h0_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h0",
            round1=["weak1", "other", "other2"],  # excluded
            weak_at_start=["weak1", "weak2"],
        ),
        _day(
            day=2,
            run_id=run_id,
            harness="h0",
            round1=["weak1", "weak2", "other"],  # 2/3
            weak_at_start=["weak1", "weak2"],
        ),
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["weak_topic_focus"] == pytest.approx(2 / 3)


def test_memory_recall_zero_without_memory() -> None:
    run_id = "h0_base_ali_seed1"
    days = [
        _day(day=1, run_id=run_id, harness="h0", round1=["A"], weak_at_start=["A"]),
        _day(day=2, run_id=run_id, harness="h0", round1=["A"], weak_at_start=["A"]),
    ]
    # Even if a stray recall line existed, h0 has no memory → 0.
    traces = [
        {
            "timestamp": "t",
            "run_id": run_id,
            "step": "recall",
            "kind": "recall",
            "data": {"topics": ["A"], "n": 4, "day": 2, "student_id": "ali"},
            "tokens": None,
        }
    ]
    row = compute_run_metrics(run_id, days, traces)
    assert row["memory_recall"] == 0.0


def test_memory_recall_uses_recall_topics() -> None:
    run_id = "h4_base_ali_seed1"
    days = [
        _day(day=1, run_id=run_id, harness="h4", round1=["A"], weak_at_start=["A", "B"]),
        _day(day=2, run_id=run_id, harness="h4", round1=["A"], weak_at_start=["A", "B"]),
        _day(day=3, run_id=run_id, harness="h4", round1=["C"], weak_at_start=["A", "B"]),
    ]
    traces = [
        {
            "timestamp": "t",
            "run_id": run_id,
            "step": "recall",
            "kind": "recall",
            "data": {"topics": ["A"], "n": 4, "day": 2, "student_id": "ali"},
            "tokens": None,
        },
        {
            "timestamp": "t",
            "run_id": run_id,
            "step": "recall",
            "kind": "recall",
            "data": {"topics": ["C"], "n": 4, "day": 3, "student_id": "ali"},
            "tokens": None,
        },
    ]
    row = compute_run_metrics(run_id, days, traces)
    # day2 hit (A in weak), day3 miss (C not in weak) → 1/2
    assert row["memory_recall"] == pytest.approx(0.5)


def test_weak_fixed_by_snapshot_not_streak() -> None:
    run_id = "h0_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h0",
            round1=["A"],
            weak_at_start=["LoRA and PEFT", "Agent memory", "BPE tokenization"],
            snapshot_weak=["LoRA and PEFT", "Agent memory", "BPE tokenization"],
        ),
        _day(
            day=2,
            run_id=run_id,
            harness="h0",
            round1=["A"],
            weak_at_start=["LoRA and PEFT", "Agent memory"],
            # Only one topic left weak → 2 of 3 fixed (snapshot rule, not streak).
            snapshot_weak=["LoRA and PEFT"],
        ),
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["weak_fixed_count"] == 2
    assert row["weak_fixed_fraction"] == pytest.approx(2 / 3)


def test_grounded_answers_not_found_without_gold() -> None:
    run_id = "h1_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h1",
            round1=["A"],
            weak_at_start=[],
            content=[
                {
                    "question": "off-notes?",
                    "answer": "Not found in the notes.",
                    "cited_pages": [],
                    "retrieved": [],
                    "gold_pdf": None,
                    "gold_page": None,
                },
                {
                    "question": "in-notes?",
                    "answer": "LoRA is low-rank.\nSources: LoRA_addendum.pdf p4",
                    "cited_pages": [{"pdf": "LoRA_addendum.pdf", "page": 4}],
                    "retrieved": [],
                    "gold_pdf": "LoRA_addendum.pdf",
                    "gold_page": 4,
                },
            ],
        )
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["grounded_answers"] == pytest.approx(1.0)


def test_grounded_answers_normalises_h1_citation_paths_and_case() -> None:
    """H1 Sources: line format with path/case/page-type noise still grounds."""
    from src.harness.base import parse_pages
    from src.metrics import normalize_page, normalize_pdf_name

    answer = (
        "At inference you can merge or keep the update separate.\n"
        "Sources: notes/LoRA_Addendum.PDF p4"
    )
    cited = parse_pages(answer)
    assert cited == [{"pdf": "notes/LoRA_Addendum.PDF", "page": 4}]
    assert normalize_pdf_name(cited[0]["pdf"]) == "lora_addendum.pdf"
    assert normalize_page(cited[0]["page"]) == 4

    run_id = "h1_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h1",
            round1=["A"],
            weak_at_start=[],
            content=[
                {
                    "question": "LoRA inference?",
                    "answer": answer,
                    "cited_pages": cited,
                    "retrieved": [],
                    "gold_pdf": "LoRA_addendum.pdf",
                    "gold_page": "4",  # string page from some exporters
                }
            ],
        )
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["grounded_answers"] == pytest.approx(1.0)


def test_format_error_counts_h5_first_label_even_after_fallback() -> None:
    run_id = "h5_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h5",
            round1=["A", "B", "C"],
            weak_at_start=[],
            format_failures=0,  # fallback repaired the Topics line
        )
    ]
    traces = [
        {
            "timestamp": "t",
            "run_id": run_id,
            "step": "check",
            "kind": "check",
            "data": {
                "reply_type": "plan",
                "first_label": "bad_topics_line",
                "final_label": "bad_topics_line",
                "retried": True,
                "fallback": True,
            },
            "tokens": None,
        }
    ]
    row = compute_run_metrics(run_id, days, traces)
    assert row["format_errors"] == 0
    assert row["bad_topics_line_first"] == 1
    assert row["h5_fallbacks"] == 1
    assert row["h5_retries"] == 1


def test_execution_report_bad_topics_from_dayline_format_failures() -> None:
    run_id = "h1_base_ali_seed1"
    days = [
        _day(
            day=1,
            run_id=run_id,
            harness="h1",
            round1=["A", "B", "C"],
            weak_at_start=[],
            format_failures=2,
        )
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["format_errors"] == 2
    report = build_execution_report([row])
    assert "**bad_topics_line**: count=1" in report
    assert run_id in report


def test_execution_report_lists_labels_with_examples(tmp_path: Path) -> None:
    run_a = "h2_base_ali_seed1"
    run_b = "h2_base_sara_seed1"
    rows = [
        compute_run_metrics(
            run_a,
            [
                _day(
                    day=1,
                    run_id=run_a,
                    harness="h2",
                    round1=["A"],
                    weak_at_start=[],
                    content=[
                        {
                            "question": "q",
                            "answer": "wrong",
                            "cited_pages": [],
                            "gold_pdf": "LoRA_addendum.pdf",
                            "gold_page": 4,
                        }
                    ],
                )
            ],
            [
                {
                    "timestamp": "t",
                    "run_id": run_a,
                    "step": "completion",
                    "kind": "llm_empty",
                    "data": {},
                    "tokens": None,
                }
            ],
        ),
        compute_run_metrics(
            run_b,
            [_day(day=1, run_id=run_b, harness="h2", round1=["A"], weak_at_start=[], student="sara")],
            [
                {
                    "timestamp": "t",
                    "run_id": run_b,
                    "step": "x",
                    "kind": "rate_limited",
                    "data": {},
                    "tokens": None,
                }
            ],
        ),
    ]
    report = build_execution_report(rows)
    assert "# Execution report" in report
    assert "## h2" in report
    for label in (
        "lost_evidence",
        "uncited_source",
        "low_evidence",
        "bad_topics_line",
        "invalid_plan_step",
        "tool_error",
        "bad_tool_args",
        "no_memory_recall",
        "ignored_weak_topic",
        "llm_empty",
        "rate_limited",
    ):
        assert f"**{label}**" in report
    assert run_a in report
    assert "llm_empty" in report
    assert run_b in report


def test_utf8_roundtrip_and_outputs(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    traces = tmp_path / "traces"
    out = tmp_path / "results"
    run_id = "h0_base_ali_seed1"
    _write_jsonl(
        raw / f"{run_id}.jsonl",
        [
            _day(
                day=1,
                run_id=run_id,
                harness="h0",
                round1=["主题"],
                weak_at_start=["主题"],
                llm_calls=1,
            )
        ],
    )
    _write_jsonl(
        traces / f"{run_id}.jsonl",
        [_llm_trace(run_id=run_id, cache_hit=False, total_tokens=3)],
    )
    rows = run_metrics(raw, traces, out)
    assert len(rows) == 1

    summary = (out / "summary.csv").read_text(encoding="utf-8")
    assert "h0_base_ali_seed1" in summary
    assert "主题" in (raw / f"{run_id}.jsonl").read_text(encoding="utf-8")

    with (out / "summary.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        got = list(reader)
    assert got[0]["run_id"] == run_id

    by_h = (out / "summary_by_harness.csv").read_text(encoding="utf-8")
    assert "h0" in by_h
    report = (out / "execution_report.md").read_text(encoding="utf-8")
    assert "Execution report" in report


def test_duplicate_run_id_raises(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    traces = tmp_path / "traces"
    run_id = "h0_base_ali_seed1"
    _write_jsonl(raw / f"{run_id}.jsonl", [_day(day=1, run_id=run_id, harness="h0", round1=["A"], weak_at_start=[])])
    # Same stem in a nested folder → collision after a folder merge.
    _write_jsonl(
        raw / "machine_b" / f"{run_id}.jsonl",
        [_day(day=1, run_id=run_id, harness="h0", round1=["A"], weak_at_start=[], host="other")],
    )
    with pytest.raises(DuplicateRunError, match="Duplicate run_id"):
        load_runs(raw, traces)


def test_multi_host_day_lines_raise() -> None:
    run_id = "h0_base_ali_seed1"
    days = [
        _day(day=1, run_id=run_id, harness="h0", round1=["A"], weak_at_start=[], host="host-a"),
        _day(day=2, run_id=run_id, harness="h0", round1=["A"], weak_at_start=[], host="host-b"),
    ]
    with pytest.raises(DuplicateRunError, match="multiple hosts"):
        compute_run_metrics(run_id, days, [])
