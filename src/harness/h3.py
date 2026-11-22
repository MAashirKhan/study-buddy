"""H3: planner-executor — one JSON plan, code execution, one compose call."""

from __future__ import annotations

import json
import re
from typing import Any

from src import trace
from src.harness.base import Harness, parse_pages, usage_tokens
from src.harness.h2 import _format_search_observation
from src.llm import llm_with_usage
from src.tools.registry import build_tools, tool_descriptions, validate_args

MAX_PLAN_STEPS = 4

_FENCE_BLOCK = re.compile(
    r"```(?:json)?\s*\r?\n?(.*?)\r?\n?```",
    re.IGNORECASE | re.DOTALL,
)


def extract_first_json_object(text: str) -> str | None:
    """
    Return the first top-level JSON object substring, or None.

    Strips optional ``` / ```json fences, then brace-matches from the first
    ``{`` (ignores braces inside strings). Trailing junk after the object is
    discarded.
    """
    raw = str(text).strip()
    if not raw:
        return None
    fence = _FENCE_BLOCK.search(raw)
    if fence is not None:
        raw = fence.group(1).strip()
    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def _plan_system_prompt(tools: dict[str, dict[str, Any]]) -> str:
    return (
        "You are a tutor for the AI4015 course. "
        "Decide which tools to call to help answer the user.\n"
        "Return ONLY a JSON object with this exact shape "
        "(no markdown, no commentary):\n"
        '{"steps": [{"tool": "<name>", "args": {...}}, ...]}\n'
        f"Use at most {MAX_PLAN_STEPS} steps. "
        "Use only the registered tools listed below with valid args.\n\n"
        f"Available tools:\n{tool_descriptions(tools)}"
    )


def _compose_system_prompt(reply_type: str) -> str:
    if reply_type == "plan":
        fmt = (
            "Reply with one line of the form: Topics: a; b; c "
            "(semicolon-separated topic names)."
        )
    else:
        fmt = (
            "End with a Sources: line listing only pages seen in tool results, "
            'or say "Not found in the notes."'
        )
    return (
        "You are a tutor for the AI4015 course. "
        "Write the final reply from the question and the tool step results.\n"
        f"{fmt}"
    )


def _loads_plan_payload(text: str) -> dict[str, Any] | None:
    """Parse plan JSON; tolerate fences / surrounding text via first object."""
    candidates: list[str] = []
    stripped = str(text).strip()
    if stripped:
        candidates.append(stripped)
    extracted = extract_first_json_object(text)
    if extracted is not None and extracted not in candidates:
        candidates.append(extracted)

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and "steps" in data:
            return data
    return None


def _parse_plan(
    text: str,
) -> tuple[list[Any], int, list[str]]:
    """
    Parse planner JSON into steps to run.

    Returns (steps_after_truncate, invalid_steps, invalid_reasons).
    Malformed JSON -> ([], 1, ["malformed_json"]).
    Extra steps beyond MAX_PLAN_STEPS are truncated and counted as invalid.
    """
    data = _loads_plan_payload(text)
    if data is None:
        return [], 1, ["malformed_json"]

    raw = data["steps"]
    if not isinstance(raw, list):
        return [], 1, ["malformed_json"]

    invalid_steps = 0
    invalid_reasons: list[str] = []
    if len(raw) > MAX_PLAN_STEPS:
        overflow = len(raw) - MAX_PLAN_STEPS
        invalid_steps += overflow
        invalid_reasons.extend(["truncated"] * overflow)
        raw = raw[:MAX_PLAN_STEPS]

    return raw, invalid_steps, invalid_reasons


def _step_invalid_reason(
    step: Any,
    tools: dict[str, dict[str, Any]],
) -> str | None:
    """Return an invalid reason, or None if the step can be executed."""
    if not isinstance(step, dict):
        return "bad_args"
    tool = step.get("tool")
    args = step.get("args")
    if not isinstance(tool, str) or tool not in tools:
        return "unknown_tool"
    if not isinstance(args, dict):
        return "bad_args"
    if validate_args(tool, args, tools) is not None:
        return "bad_args"
    return None


class H3PlannerExecutor(Harness):
    """Plan once (JSON), execute in code, compose once. No replanning."""

    name = "h3"

    def __init__(self) -> None:
        super().__init__()
        # Same tool surface as H2: no plan_review on this instance.
        self.tools = build_tools(planner=False)

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        reply_type = str(reply_type).strip().lower()
        tools = self.tools
        total_tokens = 0

        # --- PLAN ---
        plan_messages: list[dict[str, str]] = [
            {"role": "system", "content": _plan_system_prompt(tools)},
            *self._history,
            {"role": "user", "content": question},
        ]
        plan_text, plan_usage = llm_with_usage(plan_messages, run_id=run_id)
        total_tokens += usage_tokens(plan_usage)

        steps_raw, invalid_steps, invalid_reasons = _parse_plan(plan_text)
        n_steps = len(steps_raw)

        # --- EXECUTE ---
        retrieved: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()
        tools_used: list[str] = []
        step_results: list[dict[str, Any]] = []

        for idx, step in enumerate(steps_raw, start=1):
            reason = _step_invalid_reason(step, tools)
            if reason is not None:
                invalid_steps += 1
                invalid_reasons.append(reason)
                step_results.append(
                    {
                        "index": idx,
                        "status": "skipped",
                        "reason": reason,
                        "step": step,
                    }
                )
                continue

            assert isinstance(step, dict)
            tool_name = str(step["tool"])
            args = dict(step["args"])
            tools_used.append(tool_name)
            try:
                result = tools[tool_name]["fn"](**args)
            except Exception as exc:  # noqa: BLE001 — record and continue
                observation = f"ERROR: {type(exc).__name__}: {exc}"
                step_results.append(
                    {
                        "index": idx,
                        "status": "error",
                        "tool": tool_name,
                        "args": args,
                        "result": observation,
                    }
                )
                continue

            if tool_name == "search_notes":
                for chunk in result:
                    page_key = (chunk["pdf"], int(chunk["page"]))
                    if page_key not in seen_pages:
                        seen_pages.add(page_key)
                        retrieved.append(
                            {"pdf": chunk["pdf"], "page": int(chunk["page"])}
                        )
                observation = _format_search_observation(result)
            else:
                observation = str(result)

            step_results.append(
                {
                    "index": idx,
                    "status": "ok",
                    "tool": tool_name,
                    "args": args,
                    "result": observation,
                }
            )

        # --- COMPOSE ---
        results_blob = json.dumps(step_results, ensure_ascii=False, indent=2)
        compose_user = (
            f"Question: {question}\n\n"
            f"Tool step results:\n{results_blob}"
        )
        compose_messages: list[dict[str, str]] = [
            {"role": "system", "content": _compose_system_prompt(reply_type)},
            *self._history,
            {"role": "user", "content": compose_user},
        ]
        answer_text, compose_usage = llm_with_usage(
            compose_messages, run_id=run_id
        )
        total_tokens += usage_tokens(compose_usage)

        trace.log(
            run_id=run_id,
            step="plan_exec",
            kind="plan_exec",
            data={
                "reply_type": reply_type,
                "n_steps": n_steps,
                "invalid_steps": invalid_steps,
                "invalid_reasons": invalid_reasons,
                "tools_used": tools_used,
                # Keep raw planner text for debugging malformed_json / fences.
                "plan_text": str(plan_text)[:2000],
            },
            tokens={
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": total_tokens,
            },
        )

        return {
            "answer": answer_text,
            "cited_pages": parse_pages(answer_text),
            "retrieved": retrieved,
            "steps": 2,  # exactly two LLM calls; no replanning
            "tokens": total_tokens,
        }
