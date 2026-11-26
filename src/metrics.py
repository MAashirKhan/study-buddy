"""Offline metrics from simulator day lines + traces (no LLM calls)."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from src.checker import NOT_FOUND
from src.harness.base import usage_tokens

RUN_ID_RE = re.compile(r"^(h[0-5])_(.+)_([A-Za-z0-9]+)_seed(\d+)$")

FAILURE_LABELS: tuple[str, ...] = (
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
)

MEMORY_HARNESSES = frozenset({"h4", "h5"})


class DuplicateRunError(ValueError):
    """Raised when the same run_id appears twice across inputs."""


def parse_run_id(run_id: str) -> dict[str, Any]:
    """Parse ``{harness}_{ablation}_{student}_seed{seed}``."""
    match = RUN_ID_RE.match(str(run_id))
    if match is None:
        raise ValueError(f"Unrecognized run_id: {run_id!r}")
    harness, ablation, student, seed = match.groups()
    return {
        "run_id": str(run_id),
        "harness": harness,
        "ablation": ablation,
        "student": student,
        "seed": int(seed),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object in {path} line {line_no}")
            rows.append(obj)
    return rows


def _index_run_files(directory: Path, *, label: str) -> dict[str, Path]:
    """Map run_id -> path; raise if the same run_id appears twice."""
    if not directory.exists():
        return {}
    found: dict[str, Path] = {}
    for path in sorted(directory.rglob("*.jsonl")):
        if not path.is_file():
            continue
        run_id = path.stem
        if run_id in found:
            raise DuplicateRunError(
                f"Duplicate run_id {run_id!r} under {label}: "
                f"{found[run_id]} and {path}. Never merge silently."
            )
        found[run_id] = path
    return found


def _hosts_in_days(days: list[dict[str, Any]]) -> set[str]:
    hosts: set[str] = set()
    for day in days:
        host = day.get("host")
        if host is not None and str(host).strip():
            hosts.add(str(host))
    return hosts


def _is_not_found_answer(answer: str) -> bool:
    if not answer or not str(answer).strip():
        return False
    lines = [ln.strip() for ln in str(answer).strip().splitlines() if ln.strip()]
    body = [ln for ln in lines if not ln.lower().startswith("sources:")]
    if not body:
        return False
    return body[0] == NOT_FOUND and len(body) == 1


def _has_gold_page(item: dict[str, Any]) -> bool:
    page = item.get("gold_page")
    return page is not None and str(page).strip() != ""


def normalize_pdf_name(name: str | None) -> str:
    """Basename only, lowercased (handles POSIX and Windows separators)."""
    if name is None:
        return ""
    text = str(name).strip().replace("\\", "/")
    if not text:
        return ""
    base = PurePosixPath(text).name
    if not base:
        base = PureWindowsPath(str(name).strip()).name
    return base.lower()


def normalize_page(page: Any) -> int | None:
    """Parse a page number to int, or None if missing/invalid."""
    if page is None or (isinstance(page, str) and not str(page).strip()):
        return None
    try:
        return int(page)
    except (TypeError, ValueError):
        return None


def _cites_gold(item: dict[str, Any]) -> bool:
    gold_pdf = normalize_pdf_name(item.get("gold_pdf"))
    gold_page = normalize_page(item.get("gold_page"))
    if not gold_pdf or gold_page is None:
        return False
    cited = item.get("cited_pages") or []
    for entry in cited:
        if normalize_pdf_name(entry.get("pdf")) == gold_pdf and normalize_page(
            entry.get("page")
        ) == gold_page:
            return True
    return False


def _content_grounded(item: dict[str, Any]) -> bool:
    if not _has_gold_page(item):
        return _is_not_found_answer(str(item.get("answer", "")))
    return _cites_gold(item)


def _content_lost_evidence(item: dict[str, Any]) -> bool:
    """In-notes question with wrong/missing gold citation."""
    if not _has_gold_page(item):
        return False
    return not _cites_gold(item)


def _weak_topic_focus(days: list[dict[str, Any]]) -> float | None:
    planned = 0
    weak_hits = 0
    for day in days:
        if int(day["day"]) < 2:
            continue
        weak = {str(t) for t in day.get("weak_topics_at_start") or []}
        for topic in day.get("round1_topics") or []:
            planned += 1
            if str(topic) in weak:
                weak_hits += 1
    if planned == 0:
        return None
    return weak_hits / planned


def _weak_fixed(days: list[dict[str, Any]]) -> tuple[int, float | None]:
    if not days:
        return 0, None
    first = min(days, key=lambda d: int(d["day"]))
    last = max(days, key=lambda d: int(d["day"]))
    start_weak = [str(t) for t in first.get("weak_topics_at_start") or []]
    if not start_weak:
        return 0, None
    end_weak = {str(t) for t in (last.get("snapshot") or {}).get("weak") or []}
    fixed = sum(1 for t in start_weak if t not in end_weak)
    return fixed, fixed / len(start_weak)


def _grounded_answers(days: list[dict[str, Any]]) -> float | None:
    total = 0
    ok = 0
    for day in days:
        for item in day.get("content_results") or []:
            total += 1
            if _content_grounded(item):
                ok += 1
    if total == 0:
        return None
    return ok / total


def _format_errors(days: list[dict[str, Any]]) -> int:
    return sum(int(day.get("format_failures") or 0) for day in days)


def _dayline_llm_calls(days: list[dict[str, Any]]) -> int:
    return sum(int(day.get("llm_calls") or 0) for day in days)


def _memory_size_last_day(days: list[dict[str, Any]]) -> int:
    if not days:
        return 0
    last = max(days, key=lambda d: int(d["day"]))
    return int(last.get("memory_size") or 0)


def _trace_llm_cost(traces: list[dict[str, Any]]) -> tuple[int, int, int]:
    """
    Return (all_llm_calls, all_llm_tokens, api_calls).

    Harness cost counts every kind==\"llm\" line (cache hit or miss).
    ``api_calls`` counts only cache_hit false (quota planning).
    """
    calls = 0
    tokens = 0
    api_calls = 0
    for row in traces:
        if row.get("kind") != "llm":
            continue
        calls += 1
        tokens += usage_tokens(row.get("tokens"))
        data = row.get("data") or {}
        if not bool(data.get("cache_hit")):
            api_calls += 1
    return calls, tokens, api_calls


def _recall_by_day(traces: list[dict[str, Any]]) -> dict[int, list[str]]:
    by_day: dict[int, list[str]] = {}
    for row in traces:
        if row.get("kind") != "recall":
            continue
        data = row.get("data") or {}
        day = int(data["day"])
        topics = [str(t) for t in data.get("topics") or []]
        by_day[day] = topics
    return by_day


def _memory_recall(
    days: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    harness: str,
) -> float | None:
    if harness not in MEMORY_HARNESSES:
        return 0.0
    recall_days = _recall_by_day(traces)
    eligible = [d for d in days if int(d["day"]) >= 2]
    if not eligible:
        return None
    hits = 0
    for day in eligible:
        day_n = int(day["day"])
        weak = {str(t) for t in day.get("weak_topics_at_start") or []}
        recalled = recall_days.get(day_n) or []
        if any(topic in weak for topic in recalled):
            hits += 1
    return hits / len(eligible)


def _h5_check_stats(traces: list[dict[str, Any]]) -> dict[str, Any]:
    checks = [r for r in traces if r.get("kind") == "check"]
    first_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    retries = 0
    fallbacks = 0
    bad_topics_first = 0
    for row in checks:
        data = row.get("data") or {}
        first = data.get("first_label")
        final = data.get("final_label")
        if first:
            first_counts[str(first)] += 1
            if str(first) == "bad_topics_line":
                bad_topics_first += 1
        if final:
            final_counts[str(final)] += 1
        if data.get("retried"):
            retries += 1
        if data.get("fallback"):
            fallbacks += 1
    return {
        "h5_check_count": len(checks),
        "h5_retries": retries,
        "h5_fallbacks": fallbacks,
        "bad_topics_line_first": bad_topics_first,
        "h5_first_labels": dict(first_counts),
        "h5_final_labels": dict(final_counts),
    }


def _h3_plan_stats(traces: list[dict[str, Any]]) -> dict[str, Any]:
    total_invalid = 0
    reason_counts: Counter[str] = Counter()
    for row in traces:
        if row.get("kind") != "plan_exec":
            continue
        data = row.get("data") or {}
        total_invalid += int(data.get("invalid_steps") or 0)
        for reason in data.get("invalid_reasons") or []:
            reason_counts[str(reason)] += 1
    return {
        "h3_invalid_steps": total_invalid,
        "h3_invalid_reasons": dict(reason_counts),
    }


def _collect_failure_labels(
    run_id: str,
    harness: str,
    days: list[dict[str, Any]],
    traces: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Map failure label -> list of run_ids that exhibited it (here: [run_id] or [])."""
    found: dict[str, list[str]] = {label: [] for label in FAILURE_LABELS}

    def mark(label: str) -> None:
        if run_id not in found[label]:
            found[label].append(run_id)

    for day in days:
        for item in day.get("content_results") or []:
            if _content_lost_evidence(item):
                mark("lost_evidence")
        if int(day.get("format_failures") or 0) > 0:
            mark("bad_topics_line")
        if int(day["day"]) >= 2:
            weak = {str(t) for t in day.get("weak_topics_at_start") or []}
            round1 = [str(t) for t in day.get("round1_topics") or []]
            if weak and round1 and not any(t in weak for t in round1):
                mark("ignored_weak_topic")

    recall_days = _recall_by_day(traces)
    if harness in MEMORY_HARNESSES:
        for day in days:
            if int(day["day"]) < 2:
                continue
            topics = recall_days.get(int(day["day"])) or []
            if not topics:
                mark("no_memory_recall")

    for row in traces:
        kind = row.get("kind")
        data = row.get("data") or {}
        if kind == "check":
            for key in ("first_label", "final_label"):
                label = data.get(key)
                if label in ("uncited_source", "low_evidence", "bad_topics_line"):
                    mark(str(label))
        elif kind == "plan_exec":
            if int(data.get("invalid_steps") or 0) > 0:
                mark("invalid_plan_step")
            if data.get("tool_errors") or data.get("tool_error"):
                mark("tool_error")
            for step in data.get("step_results") or []:
                if isinstance(step, dict) and step.get("status") == "error":
                    mark("tool_error")
        elif kind == "tool_error":
            mark("tool_error")
        elif kind == "bad_tool_args":
            mark("bad_tool_args")
        elif kind == "llm_empty":
            mark("llm_empty")
        elif kind == "rate_limited":
            mark("rate_limited")
        elif kind in ("h2", "h5"):
            # Tool loop logged an ERROR observation after a tool call.
            obs = data.get("observation")
            if isinstance(obs, str) and obs.startswith("ERROR:"):
                mark("tool_error")

    return found


def compute_run_metrics(
    run_id: str,
    days: list[dict[str, Any]],
    traces: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute one summary row for a single run."""
    meta = parse_run_id(run_id)
    harness = meta["harness"]
    n_days = len(days)
    hosts = _hosts_in_days(days)
    if len(hosts) > 1:
        raise DuplicateRunError(
            f"run_id {run_id!r} has day lines from multiple hosts "
            f"{sorted(hosts)}; refusing to merge."
        )
    host = next(iter(hosts)) if hosts else ""

    weak_focus = _weak_topic_focus(days)
    weak_fixed_count, weak_fixed_frac = _weak_fixed(days)
    grounded = _grounded_answers(days)
    format_errors = _format_errors(days)
    day_calls = _dayline_llm_calls(days)
    trace_calls, trace_tokens, api_calls = _trace_llm_cost(traces)
    calls_per_day = (trace_calls / n_days) if n_days else None
    tokens_per_day = (trace_tokens / n_days) if n_days else None
    api_calls_per_day = (api_calls / n_days) if n_days else None
    # Day-line llm_calls counts every harness answer step; compare to all llm lines.
    mismatch = bool(n_days) and (day_calls != trace_calls)

    h5 = _h5_check_stats(traces)
    h3 = _h3_plan_stats(traces)
    memory_recall = _memory_recall(days, traces, harness)

    row: dict[str, Any] = {
        "run_id": run_id,
        "harness": harness,
        "ablation": meta["ablation"],
        "student": meta["student"],
        "seed": meta["seed"],
        "host": host,
        "n_days": n_days,
        "weak_topic_focus": weak_focus,
        "memory_recall": memory_recall,
        "weak_fixed_count": weak_fixed_count,
        "weak_fixed_fraction": weak_fixed_frac,
        "grounded_answers": grounded,
        "format_errors": format_errors,
        "bad_topics_line_first": h5["bad_topics_line_first"],
        "calls_per_day": calls_per_day,
        "tokens_per_day": tokens_per_day,
        "api_calls_per_day": api_calls_per_day,
        "llm_calls_dayline": day_calls,
        "llm_calls_trace": trace_calls,
        "llm_calls_mismatch": mismatch,
        "memory_size_last_day": _memory_size_last_day(days),
        "h5_retries": h5["h5_retries"],
        "h5_fallbacks": h5["h5_fallbacks"],
        "h5_first_labels": json.dumps(h5["h5_first_labels"], ensure_ascii=False),
        "h5_final_labels": json.dumps(h5["h5_final_labels"], ensure_ascii=False),
        "h3_invalid_steps": h3["h3_invalid_steps"],
        "h3_invalid_reasons": json.dumps(h3["h3_invalid_reasons"], ensure_ascii=False),
    }
    row["_failures"] = _collect_failure_labels(run_id, harness, days, traces)
    return row


SUMMARY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "harness",
    "ablation",
    "student",
    "seed",
    "host",
    "n_days",
    "weak_topic_focus",
    "memory_recall",
    "weak_fixed_count",
    "weak_fixed_fraction",
    "grounded_answers",
    "format_errors",
    "bad_topics_line_first",
    "calls_per_day",
    "tokens_per_day",
    "api_calls_per_day",
    "llm_calls_dayline",
    "llm_calls_trace",
    "llm_calls_mismatch",
    "memory_size_last_day",
    "h5_retries",
    "h5_fallbacks",
    "h5_first_labels",
    "h5_final_labels",
    "h3_invalid_steps",
    "h3_invalid_reasons",
)

_MEAN_STD_FIELDS: tuple[str, ...] = (
    "weak_topic_focus",
    "memory_recall",
    "weak_fixed_count",
    "weak_fixed_fraction",
    "grounded_answers",
    "format_errors",
    "bad_topics_line_first",
    "calls_per_day",
    "tokens_per_day",
    "api_calls_per_day",
    "memory_size_last_day",
    "h5_retries",
    "h5_fallbacks",
    "h3_invalid_steps",
)


def load_runs(
    raw_dir: Path,
    traces_dir: Path,
) -> list[dict[str, Any]]:
    """
    Load every run under ``raw_dir``, pairing with ``traces_dir``.

    Raises ``DuplicateRunError`` if the same run_id appears twice in either tree,
    or if day lines for one run_id come from multiple hosts.
    """
    raw_files = _index_run_files(raw_dir, label="raw")
    trace_files = _index_run_files(traces_dir, label="traces")

    rows: list[dict[str, Any]] = []
    for run_id, raw_path in sorted(raw_files.items()):
        days = _read_jsonl(raw_path)
        # Filenames are the authority; day-line run_id must match when present.
        for day in days:
            day_run = day.get("run_id")
            if day_run is not None and str(day_run) != run_id:
                raise DuplicateRunError(
                    f"Day line run_id {day_run!r} does not match file {raw_path.name}"
                )
        trace_path = trace_files.get(run_id)
        traces = _read_jsonl(trace_path) if trace_path is not None else []
        rows.append(compute_run_metrics(run_id, days, traces))
    return rows


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def summarize_by_harness(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and std of numeric metrics per (harness, ablation)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["harness"]), str(row["ablation"]))].append(row)

    out: list[dict[str, Any]] = []
    for (harness, ablation), group in sorted(groups.items()):
        agg: dict[str, Any] = {
            "harness": harness,
            "ablation": ablation,
            "n_runs": len(group),
        }
        for field in _MEAN_STD_FIELDS:
            nums = [
                float(r[field])
                for r in group
                if r.get(field) is not None and not (
                    isinstance(r[field], float) and math.isnan(r[field])
                )
            ]
            mean, std = _mean_std(nums)
            agg[f"{field}_mean"] = mean
            agg[f"{field}_std"] = std
        out.append(agg)
    return out


def build_execution_report(rows: list[dict[str, Any]]) -> str:
    """Markdown report: per harness, failure labels with up to 2 example run_ids."""
    by_harness: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {label: [] for label in FAILURE_LABELS}
    )
    for row in rows:
        harness = str(row["harness"])
        failures: dict[str, list[str]] = row.get("_failures") or {}
        for label in FAILURE_LABELS:
            for rid in failures.get(label) or []:
                bucket = by_harness[harness][label]
                if rid not in bucket:
                    bucket.append(rid)

    harnesses = sorted({str(r["harness"]) for r in rows}) or sorted(by_harness)
    lines: list[str] = ["# Execution report", ""]
    if not harnesses:
        lines.append("No runs.")
        lines.append("")
        return "\n".join(lines)

    for harness in harnesses:
        lines.append(f"## {harness}")
        lines.append("")
        label_map = by_harness.get(harness) or {label: [] for label in FAILURE_LABELS}
        for label in FAILURE_LABELS:
            rids = label_map.get(label) or []
            examples = rids[:2]
            example_txt = ", ".join(examples) if examples else "(none)"
            lines.append(
                f"- **{label}**: count={len(rids)}; examples: {example_txt}"
            )
        lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for col in columns:
                val = row.get(col)
                if isinstance(val, bool):
                    out[col] = str(val)
                elif val is None:
                    out[col] = ""
                else:
                    out[col] = val
            writer.writerow(out)


def write_outputs(
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Path]:
    """Write summary.csv, summary_by_harness.csv, execution_report.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    by_harness_path = out_dir / "summary_by_harness.csv"
    report_path = out_dir / "execution_report.md"

    public_rows = [{k: r.get(k) for k in SUMMARY_COLUMNS} for r in rows]
    _write_csv(summary_path, public_rows, list(SUMMARY_COLUMNS))

    by_harness = summarize_by_harness(rows)
    if by_harness:
        columns = list(by_harness[0].keys())
    else:
        columns = ["harness", "ablation", "n_runs"]
    _write_csv(by_harness_path, by_harness, columns)

    report = build_execution_report(rows)
    report_path.write_text(report, encoding="utf-8")

    return {
        "summary": summary_path,
        "summary_by_harness": by_harness_path,
        "execution_report": report_path,
    }


def run_metrics(
    raw_dir: Path,
    traces_dir: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Load runs, write outputs, return summary rows."""
    rows = load_runs(raw_dir, traces_dir)
    write_outputs(rows, out_dir)
    return rows
