"""Parse one ReAct-style agent step from LLM text."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_TOOL_STEP = re.compile(
    r"Thought:\s*(.*?)\s*"
    r"Action:\s*(\S+)\s*"
    r"Action Input:\s*(.*)\s*\Z",
    re.DOTALL | re.IGNORECASE,
)

_FINAL_STEP = re.compile(
    r"Thought:\s*(.*?)\s*"
    r"Final Answer:\s*(.*)\s*\Z",
    re.DOTALL | re.IGNORECASE,
)


def _error(what: str, why: str, fix: str) -> dict[str, Any]:
    return {"kind": "error", "message": f"ERROR: {what} WHY: {why} FIX: {fix}"}


def parse_step(text: str) -> dict[str, Any]:
    """
    Parse one step after stripping any ``<think>...</think>`` block.

    Returns one of:
      {"kind": "tool", "thought", "name", "args"}
      {"kind": "final", "thought", "answer"}
      {"kind": "error", "message"}
    """
    cleaned = _THINK_BLOCK.sub("", text or "").strip()
    if not cleaned:
        return _error(
            "Empty model reply.",
            "the harness cannot decide the next step.",
            "reply with Thought: then either Action + Action Input, or Final Answer.",
        )

    tool_match = _TOOL_STEP.search(cleaned)
    if tool_match is not None:
        thought = tool_match.group(1).strip()
        name = tool_match.group(2).strip()
        raw_input = tool_match.group(3).strip()
        try:
            args = json.loads(raw_input)
        except json.JSONDecodeError:
            return _error(
                "Action Input is not valid JSON.",
                "the harness cannot call the tool.",
                'write Action Input as a JSON object, e.g. {"query": "LoRA rank"}.',
            )
        if not isinstance(args, dict):
            return _error(
                "Action Input must be a JSON object.",
                "the harness cannot bind tool arguments.",
                'write Action Input as a JSON object, e.g. {"query": "LoRA rank"}.',
            )
        return {
            "kind": "tool",
            "thought": thought,
            "name": name,
            "args": args,
        }

    final_match = _FINAL_STEP.search(cleaned)
    if final_match is not None:
        # Prefer Final Answer only when there is no Action line (tool pattern missed).
        if re.search(r"(?im)^Action:\s*\S+", cleaned):
            return _error(
                "Action is present but Action Input is missing or incomplete.",
                "the harness cannot call the tool.",
                'add a line Action Input: {"query": "..."} as valid JSON.',
            )
        return {
            "kind": "final",
            "thought": final_match.group(1).strip(),
            "answer": final_match.group(2).strip(),
        }

    has_thought = bool(re.search(r"(?im)^Thought:\s*", cleaned))
    has_action = bool(re.search(r"(?im)^Action:\s*", cleaned))
    has_final = bool(re.search(r"(?im)^Final Answer:\s*", cleaned))
    has_input = bool(re.search(r"(?im)^Action Input:\s*", cleaned))

    if has_action and has_input:
        # Action Input present but JSON / structure failed the tool regex.
        input_match = re.search(
            r"(?is)Action Input:\s*(.*)\s*\Z",
            cleaned,
        )
        raw = (input_match.group(1).strip() if input_match else "")
        try:
            json.loads(raw)
        except json.JSONDecodeError:
            return _error(
                "Action Input is not valid JSON.",
                "the harness cannot call the tool.",
                'write Action Input as a JSON object, e.g. {"query": "LoRA rank"}.',
            )
        return _error(
            "Could not parse the tool step.",
            "the harness cannot call the tool.",
            "use the exact format Thought: / Action: / Action Input: <json>.",
        )

    if has_action and not has_input:
        return _error(
            "Action Input is missing.",
            "the harness cannot call the tool.",
            'add a line Action Input: {"query": "..."} as valid JSON.',
        )

    if has_thought and not has_action and not has_final:
        return _error(
            "Missing Action (or Final Answer).",
            "the harness does not know whether to call a tool or finish.",
            "after Thought: write Action: + Action Input: <json>, "
            "or Final Answer: <text>.",
        )

    if not has_thought:
        return _error(
            "Missing Thought line.",
            "every step must start with Thought: so the format stays consistent.",
            "begin with Thought: then Action + Action Input, or Final Answer.",
        )

    return _error(
        "Unrecognized step format.",
        "the harness cannot parse the next action.",
        "use Thought: then Action: + Action Input: <json>, or Final Answer:.",
    )
