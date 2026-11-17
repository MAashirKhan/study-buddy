"""Named tools the harness can call (ReAct Action / Action Input)."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from src.rag.search import search_notes
from src.tools.quiz import grade_answer, make_quiz

# Base catalog (no plan_review). Harnesses copy via build_tools(); never mutate
# this for per-harness flags — that used to leak across instances.
TOOLS: dict[str, dict[str, Any]] = {}

_PLAN_REVIEW_NAME = "plan_review"

_TYPE_NAMES: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
}


def _tool_entry(
    fn: Callable[..., Any],
    description: str,
    args: dict[str, str],
) -> dict[str, Any]:
    sig = inspect.signature(fn)
    required: list[str] = []
    for arg_name in args:
        param = sig.parameters.get(arg_name)
        if param is None or param.default is inspect.Parameter.empty:
            required.append(arg_name)
    return {
        "fn": fn,
        "description": description,
        "args": dict(args),
        "required": required,
    }


def register(
    name: str,
    fn: Callable[..., Any],
    description: str,
    args: dict[str, str],
) -> None:
    """Register a base tool under ``name`` with schema metadata."""
    TOOLS[name] = _tool_entry(fn, description, args)


def build_tools(*, planner: bool = False) -> dict[str, dict[str, Any]]:
    """
    Return a fresh tool dict for one harness instance.

    Copies the base catalog. When ``planner`` is True, includes plan_review.
    Scores are never set by a tool — only grade_answer updates them.
    """
    tools: dict[str, dict[str, Any]] = {
        name: {
            "fn": meta["fn"],
            "description": meta["description"],
            "args": dict(meta["args"]),
            "required": list(meta["required"]),
        }
        for name, meta in TOOLS.items()
    }
    if planner:
        from src.planner import plan_review_tool

        tools[_PLAN_REVIEW_NAME] = _tool_entry(
            plan_review_tool,
            "Return up to n topics for review, prioritising weak/due material.",
            {"n": "int"},
        )
    return tools


def tool_descriptions(tools: dict[str, dict[str, Any]]) -> str:
    """Return a prompt-ready list of tools from ``tools``."""
    lines: list[str] = []
    for name, meta in tools.items():
        arg_parts = [f"{arg}: {typ}" for arg, typ in meta["args"].items()]
        args_str = ", ".join(arg_parts)
        lines.append(f"- {name}({args_str}): {meta['description']}")
    return "\n".join(lines)


def _type_ok(value: Any, type_name: str) -> bool:
    expected = _TYPE_NAMES.get(type_name)
    if expected is None:
        return False
    if expected is int:
        return type(value) is int
    if expected is float:
        return type(value) in (int, float) and type(value) is not bool
    if expected is bool:
        return type(value) is bool
    return isinstance(value, expected)


def validate_args(
    name: str,
    args: dict[str, Any],
    tools: dict[str, dict[str, Any]],
) -> str | None:
    """
    Return an error message if a required arg is missing or has the wrong type.
    Returns None when args are valid for ``tools``.
    """
    if name not in tools:
        known = ", ".join(sorted(tools)) or "(none)"
        return (
            f"ERROR: Unknown tool {name!r}. "
            f"WHY: the harness can only call registered tools. "
            f"FIX: use one of: {known}."
        )

    meta = tools[name]
    schema: dict[str, str] = meta["args"]
    required: list[str] = meta["required"]

    if not isinstance(args, dict):
        return (
            "ERROR: Action Input must be a JSON object. "
            "WHY: the harness cannot bind tool arguments. "
            'FIX: write Action Input as a JSON object, e.g. {"query": "LoRA rank"}.'
        )

    for arg_name in required:
        if arg_name not in args:
            type_name = schema[arg_name]
            return (
                f"ERROR: Missing required argument {arg_name!r}. "
                f"WHY: the tool cannot run without it. "
                f"FIX: include {arg_name!r} in Action Input as a JSON {type_name}."
            )

    for arg_name, value in args.items():
        if arg_name not in schema:
            continue
        type_name = schema[arg_name]
        if not _type_ok(value, type_name):
            got = type(value).__name__
            return (
                f"ERROR: Argument {arg_name!r} has the wrong type "
                f"(got {got}, expected {type_name}). "
                f"WHY: the tool cannot run with invalid argument types. "
                f"FIX: pass {arg_name!r} as a JSON {type_name}."
            )

    return None


register(
    "search_notes",
    search_notes,
    "Search the AI4015 course notes and return the top matching chunks.",
    {"query": "str", "k": "int"},
)
register(
    "make_quiz",
    make_quiz,
    "Return one multiple-choice quiz question for a course topic "
    "(id, topic, question, options only — no answer). "
    "Pass exclude_ids to skip questions already asked.",
    {"topic": "str", "exclude_ids": "list"},
)
register(
    "grade_answer",
    grade_answer,
    "Grade a quiz answer by question id and chosen option index (0-3). "
    "Returns whether the choice is correct plus explanation and source page.",
    {"qid": "str", "chosen_idx": "int"},
)
