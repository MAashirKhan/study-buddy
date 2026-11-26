"""H2: ReAct-style tool loop over registered tools (search_notes)."""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from src import trace
from src.harness.base import Harness, parse_pages, usage_tokens
from src.harness.parser import parse_step
from src.llm import llm_with_usage
from src.tools.registry import build_tools, tool_descriptions, validate_args

_MAX_STEPS = 6
_CHUNK_TEXT_LIMIT = 600

_STEP_FORMAT = (
    "Use this exact step format.\n"
    "To call a tool:\n"
    "Thought: <reasoning>\n"
    "Action: <tool_name>\n"
    "Action Input: <json object>\n"
    "\n"
    "When you can answer:\n"
    "Thought: <reasoning>\n"
    "Final Answer: <answer text>\n"
    "Sources: LoRA_addendum.pdf p4; topic10_memory.pdf p5\n"
    "(Use real PDF names and pages from observations; never <pdf> placeholders.)\n"
)


def _format_search_observation(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No results."
    blocks: list[str] = []
    for chunk in results:
        text = str(chunk.get("text", ""))[:_CHUNK_TEXT_LIMIT]
        blocks.append(f"[{chunk['pdf']} p{chunk['page']}]\n{text}")
    return "\n\n".join(blocks)


def _action_key(name: str, args: dict[str, Any]) -> str:
    return json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False)


def _bad_tool_args_observation(
    name: str,
    fn: Callable[..., Any],
    args: dict[str, Any],
) -> str | None:
    """
    If ``args`` cannot bind to ``fn``, return an error observation string.

    Uses ``inspect.signature(fn).bind`` only — does not call ``fn``, so
    TypeErrors raised inside the tool are not caught here.
    """
    try:
        inspect.signature(fn).bind(**args)
    except TypeError:
        expected = list(inspect.signature(fn).parameters)
        got = list(args.keys())
        return json.dumps(
            {
                "error": (
                    f"Bad arguments for {name}: got {got}; expected {expected}"
                )
            },
            ensure_ascii=False,
        )
    return None


def _log_bad_tool_args(
    *,
    run_id: str,
    step: str,
    tool: str,
    fn: Callable[..., Any],
    args: dict[str, Any],
) -> None:
    """Write one ``kind=bad_tool_args`` trace line for the execution report."""
    trace.log(
        run_id=run_id,
        step=step,
        kind="bad_tool_args",
        data={
            "label": "bad_tool_args",
            "tool": tool,
            "got": list(args.keys()),
            "expected": list(inspect.signature(fn).parameters),
        },
    )


class H2ToolLoop(Harness):
    name = "h2"

    def __init__(self) -> None:
        super().__init__()
        self.tools = build_tools(planner=False)

    def _system_prompt(self) -> str:
        return (
            "You are a tutor for the AI4015 course. "
            "Use tools to read the notes before answering.\n"
            f"{_STEP_FORMAT}\n"
            f"Available tools:\n{tool_descriptions(self.tools)}\n\n"
            "The Final Answer must end with a Sources: line listing only pages "
            'seen in observations, or say "Not found in the notes."'
        )

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        del reply_type  # H2 does not verify by reply type.
        tools = self.tools
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt()},
            *self._history,
            {"role": "user", "content": question},
        ]

        retrieved: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()
        total_tokens = 0
        last_action: str | None = None
        steps = 0

        for step_idx in range(1, _MAX_STEPS + 1):
            text, usage = llm_with_usage(messages, run_id=run_id)
            steps = step_idx
            total_tokens += usage_tokens(usage)
            messages.append({"role": "assistant", "content": text})

            parsed = parse_step(text)
            thought = parsed.get("thought", "")
            action_name: str | None = None
            action_args: dict[str, Any] | None = None
            observation = ""

            if parsed["kind"] == "final":
                answer = parsed["answer"]
                observation = ""
                trace.log(
                    run_id=run_id,
                    step=f"step_{step_idx}",
                    kind="h2",
                    data={
                        "thought": thought,
                        "action": None,
                        "args": None,
                        "observation_length": 0,
                    },
                    tokens=usage,
                )
                return {
                    "answer": answer,
                    "cited_pages": parse_pages(answer),
                    "retrieved": retrieved,
                    "steps": steps,
                    "tokens": total_tokens,
                }

            if parsed["kind"] == "error":
                observation = parsed["message"]
            else:
                action_name = parsed["name"]
                action_args = parsed["args"]
                key = _action_key(action_name, action_args)
                if last_action is not None and key == last_action:
                    stop_msg = "Stopped: repeated the same action."
                    trace.log(
                        run_id=run_id,
                        step=f"step_{step_idx}",
                        kind="h2",
                        data={
                            "thought": thought,
                            "action": action_name,
                            "args": action_args,
                            "observation_length": len(stop_msg),
                        },
                        tokens=usage,
                    )
                    return {
                        "answer": stop_msg,
                        "cited_pages": [],
                        "retrieved": retrieved,
                        "steps": steps,
                        "tokens": total_tokens,
                    }
                last_action = key

                if action_name not in tools:
                    known = ", ".join(sorted(tools)) or "(none)"
                    observation = (
                        f"ERROR: Unknown tool {action_name!r}. "
                        f"WHY: the harness can only call registered tools. "
                        f"FIX: use one of: {known}."
                    )
                else:
                    fn = tools[action_name]["fn"]
                    bind_err = _bad_tool_args_observation(
                        action_name, fn, action_args
                    )
                    if bind_err is not None:
                        observation = bind_err
                        _log_bad_tool_args(
                            run_id=run_id,
                            step=f"bad_tool_args_{step_idx}",
                            tool=action_name,
                            fn=fn,
                            args=action_args,
                        )
                    else:
                        err = validate_args(action_name, action_args, tools)
                        if err is not None:
                            observation = err
                        else:
                            result = fn(**action_args)
                            if action_name == "search_notes":
                                for chunk in result:
                                    page_key = (chunk["pdf"], int(chunk["page"]))
                                    if page_key not in seen_pages:
                                        seen_pages.add(page_key)
                                        retrieved.append(
                                            {
                                                "pdf": chunk["pdf"],
                                                "page": int(chunk["page"]),
                                            }
                                        )
                                observation = _format_search_observation(result)
                            else:
                                observation = str(result)

            trace.log(
                run_id=run_id,
                step=f"step_{step_idx}",
                kind="h2",
                data={
                    "thought": thought,
                    "action": action_name,
                    "args": action_args,
                    "observation_length": len(observation),
                },
                tokens=usage,
            )
            messages.append(
                {"role": "user", "content": f"Observation:\n{observation}"}
            )

        return {
            "answer": "No answer within 6 steps.",
            "cited_pages": [],
            "retrieved": retrieved,
            "steps": steps,
            "tokens": total_tokens,
        }
