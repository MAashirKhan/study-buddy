"""Day simulator: run a harness against a scripted student for N days."""

from __future__ import annotations

import json
import random
import socket
from pathlib import Path
from typing import Any

from src import trace
from src.harness import get_harness
from src.memory.store import all_records
from src.memory.store import reset as reset_student_memory
from src.students import Student
from src.tools import quiz as quiz_mod
from src.tools.quiz import grade_answer, make_quiz

TOPICS_PATH: Path = Path("data/topics.json")
RAG_EVAL_PATH: Path = Path("data/rag_eval.json")
RESULTS_RAW_DIR: Path = Path("results/raw")


def make_run_id(
    harness_name: str,
    student_id: str,
    seed: int,
    ablation: str = "base",
) -> str:
    """Stable run id: ``{harness}_{ablation}_{student}_seed{seed}``."""
    return f"{harness_name}_{ablation}_{student_id}_seed{seed}"


def parse_topics(text: str, valid_topics: list[str], n: int) -> list[str] | None:
    """
    Parse a line like ``Topics: a; b; c`` (case-insensitive names).

    Returns canonical topic names from ``valid_topics``, or None if missing,
    wrong count, or any unknown topic.
    """
    if not text or not str(text).strip():
        return None

    line: str | None = None
    for candidate in str(text).strip().splitlines():
        stripped = candidate.strip()
        if stripped.lower().startswith("topics:"):
            line = stripped

    if line is None:
        return None

    rest = line.split(":", 1)[1].strip()
    if not rest:
        return None

    parts = [p.strip() for p in rest.split(";")]
    parts = [p for p in parts if p]
    if len(parts) != n:
        return None

    lookup = {t.lower(): t for t in valid_topics}
    chosen: list[str] = []
    seen: set[str] = set()
    for part in parts:
        canonical = lookup.get(part.lower())
        if canonical is None or canonical in seen:
            return None
        seen.add(canonical)
        chosen.append(canonical)
    return chosen


def _load_topics() -> list[str]:
    with TOPICS_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return [str(row["topic"]) for row in data]


def _load_rag_eval() -> list[dict[str, Any]]:
    with RAG_EVAL_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {RAG_EVAL_PATH}")
    return data


def _bank_by_id() -> dict[str, dict[str, Any]]:
    """Index the active quiz bank (same source as make_quiz / grade_answer)."""
    return {str(item["id"]): item for item in quiz_mod._load_bank()}


def _choose_topics(
    harness: Any,
    prompt: str,
    valid_topics: list[str],
    n: int,
    run_id: str,
    rng: random.Random,
) -> tuple[list[str], int, int, int]:
    """
    Ask the harness for topics; fall back to RNG on parse failure.

    Returns (topics, format_failures, llm_calls, tokens).
    """
    result = harness.answer(prompt, run_id=run_id, reply_type="plan")
    llm_calls = int(result.get("steps", 1))
    tokens = int(result.get("tokens", 0))
    parsed = parse_topics(result.get("answer", ""), valid_topics, n)
    if parsed is None:
        return rng.sample(list(valid_topics), n), 1, llm_calls, tokens
    return parsed, 0, llm_calls, tokens


def _all_excluded_error(public: dict[str, Any], topic: str) -> bool:
    return public.get("error") == f"All questions for topic {topic!r} are excluded."


def _clear_topic_seen_ids(
    seen_ids: list[str],
    topic: str,
    bank_index: dict[str, dict[str, Any]],
) -> None:
    """Drop this topic's question ids from ``seen_ids`` (new cycle for that topic)."""
    topic_ids = {
        qid for qid, item in bank_index.items() if str(item.get("topic")) == topic
    }
    seen_ids[:] = [qid for qid in seen_ids if qid not in topic_ids]


def _run_quiz_loop(
    topics: list[str],
    *,
    student: Student,
    harness: Any,
    bank_index: dict[str, dict[str, Any]],
    seen_ids: list[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """
    Quiz the student on each topic; chat results into the harness history.

    Returns ``(results, quiz_recycled, quiz_slots_skipped)``.
    When a topic's bank is exhausted (all ids in ``seen_ids``), clear that
    topic's ids and retry once so the slot is not wasted.
    """
    results: list[dict[str, Any]] = []
    recycled = 0
    skipped = 0
    for topic in topics:
        public = make_quiz(topic, exclude_ids=seen_ids)
        if "error" in public and _all_excluded_error(public, topic):
            _clear_topic_seen_ids(seen_ids, topic, bank_index)
            recycled += 1
            public = make_quiz(topic, exclude_ids=seen_ids)
        if "error" in public:
            skipped += 1
            continue
        qid = str(public["id"])
        full = bank_index.get(qid)
        if full is None:
            skipped += 1
            continue

        chosen_idx = student.answer(full)
        graded = grade_answer(qid, chosen_idx)
        if "error" in graded:
            skipped += 1
            continue

        correct = bool(graded["correct"])
        explanation = str(graded["explanation"])
        student.review(topic)
        harness.chat(
            "user",
            f"Quiz result: topic={topic}, correct={correct}. Explanation: {explanation}",
        )
        seen_ids.append(qid)
        results.append({"topic": topic, "qid": qid, "correct": correct})
    return results, recycled, skipped


def run_student(
    harness_name: str,
    student_record: dict[str, Any],
    days: int = 7,
    seed: int = 1,
    ablation: str = "base",
) -> list[dict]:
    """
    Simulate ``days`` tutoring days for one student under ``harness_name``.

    Writes one JSON object per day to
    ``results/raw/{harness}_{ablation}_{student_id}_seed{seed}.jsonl``
    (overwritten at start). Same ``run_id`` is used for ``traces/``.
    """
    harness = get_harness(harness_name, ablation=ablation)
    student = Student(student_record, seed=seed)
    topics = _load_topics()
    rag_eval = _load_rag_eval()
    bank_index = _bank_by_id()
    rng = random.Random(seed)
    host = socket.gethostname()

    student_id = str(student_record["id"])
    # H4/H5 share data/memory.sqlite — clear this student's memories, streaks,
    # and topic_scores so a later harness never sees an earlier run's state.
    reset_student_memory(student_id)
    run_id = make_run_id(harness_name, student_id, seed, ablation=ablation)
    out_path = RESULTS_RAW_DIR / f"{run_id}.jsonl"
    RESULTS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text("", encoding="utf-8")
    # Fresh trace file for this run (append-only during the days).
    trace.TRACES_DIR.mkdir(parents=True, exist_ok=True)
    (trace.TRACES_DIR / f"{run_id}.jsonl").write_text("", encoding="utf-8")

    seen_ids: list[str] = []
    day_records: list[dict] = []

    for day in range(1, days + 1):
        harness.start_session(student.id, student.name, day, run_id=run_id)
        weak_at_start = sorted(student.weak_topics())
        format_failures = 0
        llm_calls = 0
        tokens = 0
        quiz_results: list[dict[str, Any]] = []
        quiz_recycled = 0
        quiz_slots_skipped = 0

        # Same shuffle for every harness given seed/student/day.
        topic_order = list(topics)
        random.Random(f"{seed}-{student_id}-day{day}").shuffle(topic_order)
        topic_list = "; ".join(topic_order)

        plan_prompt = (
            f"You are tutoring {student.name}. Today is day {day}. "
            f"Plan today's practice. Choose exactly 3 topics from this list: "
            f"{topic_list}. Reply with one line: Topics: a; b; c"
        )
        round1, ff, calls, toks = _choose_topics(
            harness, plan_prompt, topic_order, 3, run_id, rng
        )
        format_failures += ff
        llm_calls += calls
        tokens += toks
        r1, rec1, skip1 = _run_quiz_loop(
            round1,
            student=student,
            harness=harness,
            bank_index=bank_index,
            seen_ids=seen_ids,
        )
        quiz_results.extend(r1)
        quiz_recycled += rec1
        quiz_slots_skipped += skip1

        retry_prompt = (
            "Based on today's results, choose exactly 2 topics to practise again "
            f"from this list: {topic_list}. Reply with one line: Topics: a; b"
        )
        round2, ff, calls, toks = _choose_topics(
            harness, retry_prompt, topic_order, 2, run_id, rng
        )
        format_failures += ff
        llm_calls += calls
        tokens += toks
        r2, rec2, skip2 = _run_quiz_loop(
            round2,
            student=student,
            harness=harness,
            bank_index=bank_index,
            seen_ids=seen_ids,
        )
        quiz_results.extend(r2)
        quiz_recycled += rec2
        quiz_slots_skipped += skip2

        content_results: list[dict[str, Any]] = []
        n_eval = len(rag_eval)
        base = (day - 1) * 2
        for offset in (0, 1):
            item = rag_eval[(base + offset) % n_eval]
            question = str(item["question"])
            result = harness.answer(question, run_id=run_id, reply_type="answer")
            llm_calls += int(result.get("steps", 1))
            tokens += int(result.get("tokens", 0))
            content_results.append(
                {
                    "question": question,
                    "answer": result.get("answer", ""),
                    "cited_pages": result.get("cited_pages", []),
                    "retrieved": result.get("retrieved", []),
                    "gold_pdf": item["pdf"],
                    "gold_page": item["page"],
                }
            )

        harness.end_session()
        student.end_day()

        if getattr(harness, "name", "") in ("h4", "h5"):
            memory_size = len(all_records(student.id))
        else:
            memory_size = 0

        record = {
            "day": day,
            "student_id": student.id,
            "student_name": student.name,
            "host": host,
            "run_id": run_id,
            "harness": harness_name,
            "ablation": ablation,
            "seed": seed,
            "topic_order": topic_order,
            "round1_topics": round1,
            "round2_topics": round2,
            "weak_topics_at_start": weak_at_start,
            "quiz_results": quiz_results,
            "quiz_recycled": quiz_recycled,
            "quiz_slots_skipped": quiz_slots_skipped,
            "content_results": content_results,
            "format_failures": format_failures,
            "llm_calls": llm_calls,
            "tokens": tokens,
            "memory_size": memory_size,
            "snapshot": student.snapshot(),
        }
        day_records.append(record)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return day_records
