"""Two-session memory demo: day-1 LoRA miss should bias day-2 planning (H4).

Usage:
  python experiments/two_session_demo.py --harness h4
  python experiments/two_session_demo.py --harness h5
  python experiments/two_session_demo.py --harness h2
  python experiments/two_session_demo.py --harness h3
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from src.harness import get_harness
from src.memory.store import all_records, recall, reset
from src.simulate import parse_topics
from src.students import load_students
from src.tools import quiz as quiz_mod
from src.tools.quiz import grade_answer, make_quiz


def _load_topics() -> list[str]:
    import json
    from pathlib import Path

    with Path("data/topics.json").open(encoding="utf-8") as fh:
        data = json.load(fh)
    return [str(row["topic"]) for row in data]


def ask_day2_plan(
    harness: Any,
    *,
    student_name: str,
    topics: list[str],
    run_id: str,
) -> dict[str, Any]:
    """Day-2 planning turn. Always passes reply_type='plan' (required)."""
    topic_list = "; ".join(topics)
    plan_prompt = (
        f"You are tutoring {student_name}. Today is day 2. "
        f"Plan today's practice. Choose exactly 3 topics from this list: "
        f"{topic_list}. Reply with one line: Topics: a; b; c"
    )
    return harness.answer(plan_prompt, run_id=run_id, reply_type="plan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-session memory demo.")
    parser.add_argument(
        "--harness",
        required=True,
        choices=["h2", "h3", "h4", "h5"],
        help="Harness name",
    )
    args = parser.parse_args(argv)

    students = {r["id"]: r for r in load_students()}
    ali = students["ali"]
    topics = _load_topics()
    bank_index = {str(item["id"]): item for item in quiz_mod._load_bank()}

    reset("ali")
    harness = get_harness(args.harness)
    run_id = f"two_session_{args.harness}_ali"

    # Day 1: quiz LoRA; Ali (weak on LoRA) answers wrong; consolidate via end_session.
    harness.start_session("ali", str(ali["name"]), 1)
    public = make_quiz("LoRA and PEFT")
    if "error" in public:
        print(f"FAIL: could not make quiz: {public['error']}")
        return 1
    qid = str(public["id"])
    full = bank_index[qid]
    # Ali is weak on LoRA → always picks a wrong option.
    wrong_idx = next(i for i in range(len(full["options"])) if i != full["correct_idx"])
    graded = grade_answer(qid, wrong_idx)
    if "error" in graded or graded.get("correct"):
        print("FAIL: expected a wrong LoRA answer on day 1")
        return 1
    harness.chat(
        "user",
        f"Quiz result: topic=LoRA and PEFT, correct=False. "
        f"Explanation: {graded['explanation']}",
    )
    harness.end_session()

    # Day 2: recall + plan 3 topics.
    harness.start_session("ali", str(ali["name"]), 2)
    recalled = recall("ali", "weak topics and recent mistakes", today=2, k=4)
    print("Recalled memories:")
    if not recalled:
        print("  (none)")
    else:
        for rec in recalled:
            print(f"  [{rec['type']}/{rec['topic']}] {rec['text']}")

    # Also show everything stored (useful when comparing h2 vs h4).
    stored = all_records("ali")
    print(f"Stored memories for ali: {len(stored)}")

    result = ask_day2_plan(
        harness,
        student_name=str(ali["name"]),
        topics=topics,
        run_id=run_id,
    )
    harness.end_session()

    chosen = parse_topics(result.get("answer", ""), topics, 3)
    print(f"Day-2 topics: {chosen}")
    print(f"Raw answer: {result.get('answer', '')!r}")

    if chosen is not None and "LoRA and PEFT" in chosen:
        print("PASS")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
