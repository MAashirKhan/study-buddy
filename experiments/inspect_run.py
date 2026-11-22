"""Print a readable per-day dump of one simulator run (no LLM calls).

Usage:
  python -m experiments.inspect_run h4_base_ali_seed1
  python -m experiments.inspect_run h4_base_ali_seed1 --raw results/raw --traces traces
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.metrics import parse_run_id


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _load_optional(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return _read_jsonl(path)


def _recall_for_day(traces: list[dict[str, Any]], day: int) -> list[str]:
    topics: list[str] = []
    for row in traces:
        if row.get("kind") != "recall":
            continue
        data = row.get("data") or {}
        if int(data.get("day", -1)) != int(day):
            continue
        topics = [str(t) for t in data.get("topics") or []]
    return topics


def _plan_review_for_day(
    plan_traces: list[dict[str, Any]],
    day: int,
) -> list[Any]:
    items: list[Any] = []
    for row in plan_traces:
        if row.get("kind") != "plan_review":
            continue
        data = row.get("data") or {}
        if int(data.get("day", -1)) != int(day):
            continue
        items = list(data.get("topics") or [])
    return items


def _print_day(
    day_row: dict[str, Any],
    *,
    traces: list[dict[str, Any]],
    plan_traces: list[dict[str, Any]],
) -> None:
    day = int(day_row["day"])
    print(f"=== day {day} ===")
    print(f"  weak_topics_at_start: {day_row.get('weak_topics_at_start')}")
    print(f"  round1_topics:        {day_row.get('round1_topics')}")
    print(f"  round2_topics:        {day_row.get('round2_topics')}")
    print(f"  quiz_results:         {json.dumps(day_row.get('quiz_results') or [], ensure_ascii=False)}")
    print(f"  recalled topics:      {_recall_for_day(traces, day)}")
    print(
        f"  plan_review:          "
        f"{json.dumps(_plan_review_for_day(plan_traces, day), ensure_ascii=False)}"
    )
    print(f"  format_failures:      {day_row.get('format_failures')}")
    print(f"  memory_size:          {day_row.get('memory_size')}")
    print()


def inspect_run(
    run_id: str,
    *,
    raw_dir: Path,
    traces_dir: Path,
) -> int:
    meta = parse_run_id(run_id)
    raw_path = raw_dir / f"{run_id}.jsonl"
    if not raw_path.is_file():
        print(f"error: missing raw file {raw_path}", file=sys.stderr)
        return 1

    days = _read_jsonl(raw_path)
    traces = _load_optional(traces_dir / f"{run_id}.jsonl")
    plan_traces = _load_optional(traces_dir / f"plan_{meta['student']}.jsonl")
    checks = [r for r in traces if r.get("kind") == "check"]

    print(f"run_id={run_id}")
    print(
        f"harness={meta['harness']} ablation={meta['ablation']} "
        f"student={meta['student']} seed={meta['seed']}"
    )
    print(f"raw_days={len(days)} trace_lines={len(traces)}")
    print()

    for day_row in days:
        _print_day(
            day_row,
            traces=traces,
            plan_traces=plan_traces,
        )

    print("=== check traces (whole run) ===")
    if not checks:
        print("  (none)")
    for row in checks:
        data = row.get("data") or {}
        print(
            f"  reply_type={data.get('reply_type')} "
            f"first_label={data.get('first_label')!r} "
            f"final_label={data.get('final_label')!r} "
            f"retried={data.get('retried')} "
            f"fallback={data.get('fallback')}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect one Study Buddy run (raw + traces; no LLM)."
    )
    parser.add_argument("run_id", help="e.g. h4_base_ali_seed1")
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("results/raw"),
        help="Directory of day JSONL files (default results/raw)",
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=Path("traces"),
        help="Directory of trace JSONL files (default traces)",
    )
    args = parser.parse_args(argv)
    return inspect_run(args.run_id, raw_dir=args.raw, traces_dir=args.traces)


if __name__ == "__main__":
    sys.exit(main())
