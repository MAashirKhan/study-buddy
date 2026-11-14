"""Unit tests for simulated students (no LLM)."""

from __future__ import annotations

from src.students import Student, load_students


def _question(
    topic: str,
    *,
    correct_idx: int = 0,
    n_options: int = 4,
) -> dict:
    return {
        "id": "q1",
        "topic": topic,
        "question": "Example?",
        "options": [f"opt{i}" for i in range(n_options)],
        "correct_idx": correct_idx,
    }


def _record(
    *,
    student_id: str = "ali",
    name: str = "Ali",
    weak: list[str] | None = None,
    learn_rate: float = 0.4,
    forget_rate: float = 0.1,
) -> dict:
    return {
        "id": student_id,
        "name": name,
        "split": "dev",
        "weak": list(weak or ["LoRA and PEFT"]),
        "learn_rate": learn_rate,
        "forget_rate": forget_rate,
    }


def test_same_seed_identical_behaviour() -> None:
    record = _record(weak=["LoRA and PEFT", "Agent memory"], learn_rate=0.5)
    q_weak = _question("LoRA and PEFT", correct_idx=2)
    q_strong = _question("Pretraining", correct_idx=1)

    a = Student(record, seed=42)
    b = Student(record, seed=42)

    answers_a: list[int] = []
    answers_b: list[int] = []
    for _ in range(20):
        answers_a.append(a.answer(q_strong))
        answers_b.append(b.answer(q_strong))
        answers_a.append(a.answer(q_weak))
        answers_b.append(b.answer(q_weak))

    for _ in range(5):
        a.review("LoRA and PEFT")
        b.review("LoRA and PEFT")
        a.end_day()
        b.end_day()

    assert answers_a == answers_b
    assert a.snapshot() == b.snapshot()
    assert a.weak_topics() == b.weak_topics()


def test_weak_topic_always_wrong() -> None:
    topic = "LoRA and PEFT"
    student = Student(_record(weak=[topic]), seed=1)

    for correct_idx in range(4):
        q = _question(topic, correct_idx=correct_idx)
        for _ in range(10):
            chosen = student.answer(q)
            assert chosen != correct_idx
            # Fixed wrong option: first index that is not correct.
            expected = next(i for i in range(4) if i != correct_idx)
            assert chosen == expected


def test_repeated_reviews_fix_weak_topic() -> None:
    topic = "Agent memory"
    student = Student(
        _record(weak=[topic], learn_rate=0.9),
        seed=7,
    )
    assert topic in student.weak_topics()

    for _ in range(40):
        student.review(topic)
        if topic not in student.weak_topics():
            break

    assert topic not in student.weak_topics()
    assert student.reviews[topic] >= 1


def test_fixed_topic_can_be_forgotten() -> None:
    topic = "BPE tokenization"
    student = Student(
        _record(weak=[topic], learn_rate=1.0, forget_rate=1.0),
        seed=3,
    )

    for _ in range(40):
        student.review(topic)
        if topic not in student.weak_topics():
            break
    assert topic not in student.weak_topics()

    # 3+ days without reviewing the topic → forget with forget_rate 1.0.
    for _ in range(3):
        student.end_day()
        assert topic not in student.weak_topics()

    student.end_day()
    assert topic in student.weak_topics()


def test_load_students_dev_returns_three() -> None:
    students = load_students("dev")
    assert len(students) == 3
    assert {s["id"] for s in students} == {"ali", "sara", "hamza"}
    assert all(s["split"] == "dev" for s in students)
    assert all("name" in s for s in students)


def test_snapshot_includes_name() -> None:
    student = Student(_record(name="Sara", student_id="sara"), seed=1)
    snap = student.snapshot()
    assert snap["name"] == "Sara"
    assert snap["day"] == 1
    assert isinstance(snap["weak"], list)
    assert isinstance(snap["reviews"], dict)
