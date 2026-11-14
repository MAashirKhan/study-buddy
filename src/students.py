"""Simulated students for harness evaluation (no LLM)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

STUDENTS_PATH: Path = Path("data/students.json")


def load_students(split: str | None = None) -> list[dict]:
    """Load student records from data/students.json, optionally by split."""
    with STUDENTS_PATH.open(encoding="utf-8") as fh:
        records: list[dict] = json.load(fh)
    if split is None:
        return records
    return [r for r in records if r.get("split") == split]


class Student:
    """One simulated student with spaced learning / forgetting."""

    def __init__(self, record: dict[str, Any], seed: int | str) -> None:
        self.id: str = str(record["id"])
        self.name: str = str(record["name"])
        self.learn_rate: float = float(record["learn_rate"])
        self.forget_rate: float = float(record["forget_rate"])

        self._rng = random.Random(f"{seed}-{self.id}")
        self._original_weak: frozenset[str] = frozenset(record["weak"])

        self.weak: set[str] = set(record["weak"])
        self.reviews: dict[str, int] = {}
        self.last_review_day: dict[str, int] = {}
        self.day: int = 1

    def answer(self, question: dict[str, Any]) -> int:
        """
        Choose an option index for ``question``.

        ``question`` is a bank record (includes ``correct_idx``) so the
        simulator can pick wrong answers without exposing the key to the tutor.
        """
        topic = str(question["topic"])
        options = question["options"]
        correct_idx = int(question["correct_idx"])
        n = len(options)

        if topic in self.weak:
            for i in range(n):
                if i != correct_idx:
                    return i
            raise ValueError("no wrong option available")

        if self._rng.random() < 0.9:
            return correct_idx

        wrong = [i for i in range(n) if i != correct_idx]
        return self._rng.choice(wrong)

    def review(self, topic: str) -> None:
        """Apply learning after the student sees a graded quiz + explanation."""
        count = self.reviews.get(topic, 0) + 1
        self.reviews[topic] = count
        self.last_review_day[topic] = self.day

        if topic in self.weak:
            p_fix = min(0.95, self.learn_rate * (1 + 0.5 * (count - 1)))
            if self._rng.random() < p_fix:
                self.weak.discard(topic)

    def end_day(self) -> None:
        """Possibly forget fixed originally-weak topics, then advance the day."""
        for topic in sorted(self._original_weak):
            if topic in self.weak:
                continue
            last = self.last_review_day.get(topic)
            if last is None:
                continue
            if self.day - last >= 3 and self._rng.random() < self.forget_rate:
                self.weak.add(topic)
        self.day += 1

    def weak_topics(self) -> set[str]:
        """Return a copy of the current weak-topic set."""
        return set(self.weak)

    def snapshot(self) -> dict[str, Any]:
        """Compact state for logging."""
        return {
            "day": self.day,
            "name": self.name,
            "weak": sorted(self.weak),
            "reviews": dict(self.reviews),
        }
