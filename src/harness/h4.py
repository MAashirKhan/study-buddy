"""H4: H2 tool loop plus long-term student memory."""

from __future__ import annotations

import re
from typing import Any

import src.harness.h2 as h2_mod
from src.harness.h2 import H2ToolLoop
from src.harness.h2 import _system_prompt as h2_system_prompt
from src.memory.consolidate import consolidate
from src.memory.forget import forget
from src.memory.store import recall

_QUIZ_RESULT = re.compile(
    r"Quiz result:\s*topic=(.+?),\s*correct=(True|False)\b",
    re.IGNORECASE,
)


def _session_results_from_history(
    history: list[dict[str, str]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for msg in history:
        content = msg.get("content") or ""
        for match in _QUIZ_RESULT.finditer(content):
            results.append(
                {
                    "topic": match.group(1).strip(),
                    "correct": match.group(2).lower() == "true",
                }
            )
    return results


class H4ToolLoopMemory(H2ToolLoop):
    """H2 tool loop with recall at session start and consolidate at end."""

    name = "h4"

    def __init__(self, forgetting: bool = True, planner: bool = False) -> None:
        super().__init__()
        self.forgetting = bool(forgetting)
        self.planner = bool(planner)
        self._memory_lines: list[str] = []
        # plan_review is registered only for planner-enabled harnesses.
        from src.tools.registry import set_planner_tools

        set_planner_tools(self.planner)

    def start_session(self, student_id: str, student_name: str, day: int) -> None:
        super().start_session(student_id, student_name, day)
        recalled = recall(
            student_id,
            "weak topics and recent mistakes",
            today=day,
            k=4,
        )
        self._memory_lines = [str(rec["text"]) for rec in recalled]

    def end_session(self) -> None:
        if self.student_id is not None and self.day is not None:
            history = list(self._history)
            consolidate(self.student_id, history, int(self.day))
            if self.forgetting:
                forget(
                    self.student_id,
                    int(self.day),
                    _session_results_from_history(history),
                )
        self._history = []
        self._memory_lines = []
        from src.planner import clear_session

        clear_session()

    def _system_prompt(self) -> str:
        base = h2_system_prompt()
        if not self._memory_lines:
            return base
        lines = "\n".join(self._memory_lines)
        return (
            f"{base}\n\n"
            "Known about this student (from earlier sessions):\n"
            f"{lines}"
        )

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        # H2 reads module-global _system_prompt at call time; swap in memory lines.
        saved = h2_mod._system_prompt
        h2_mod._system_prompt = self._system_prompt  # type: ignore[assignment]
        try:
            return super().answer(question, run_id, reply_type=reply_type)
        finally:
            h2_mod._system_prompt = saved
