"""H4: H2 tool loop plus long-term student memory."""

from __future__ import annotations

import re
from typing import Any

from src import trace
from src.harness.h2 import H2ToolLoop
from src.memory.consolidate import consolidate
from src.memory.forget import forget
from src.memory.store import recall
from src.tools.registry import build_tools


def log_recall(
    run_id: str | None,
    *,
    student_id: str,
    day: int,
    recalled: list[dict[str, Any]],
    k: int,
) -> None:
    """Write one ``kind="recall"`` trace line for metrics (no-op without run_id)."""
    if not run_id:
        return
    topics = [str(rec["topic"]) for rec in recalled if rec.get("topic") is not None]
    trace.log(
        run_id=run_id,
        step="recall",
        kind="recall",
        data={
            "topics": topics,
            "n": int(k),
            "day": int(day),
            "student_id": str(student_id),
        },
    )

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
        # Own tool set — plan_review only when planner=True for this instance.
        self.tools = build_tools(planner=self.planner)

    def start_session(
        self,
        student_id: str,
        student_name: str,
        day: int,
        *,
        run_id: str | None = None,
    ) -> None:
        super().start_session(student_id, student_name, day, run_id=run_id)
        k = 4
        recalled = recall(
            student_id,
            "weak topics and recent mistakes",
            today=day,
            k=k,
        )
        self._memory_lines = [str(rec["text"]) for rec in recalled]
        log_recall(
            self.run_id,
            student_id=student_id,
            day=day,
            recalled=recalled,
            k=k,
        )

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
        self.run_id = None
        from src.planner import clear_session

        clear_session()

    def _system_prompt(self) -> str:
        base = H2ToolLoop._system_prompt(self)
        if not self._memory_lines:
            return base
        lines = "\n".join(self._memory_lines)
        return (
            f"{base}\n\n"
            "Known about this student (from earlier sessions):\n"
            f"{lines}"
        )
