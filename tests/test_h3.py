"""Unit tests for H3 planner-executor (mocked LLM + tools)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.harness import get_harness
from src.harness.h3 import H3PlannerExecutor, MAX_PLAN_STEPS
from src.tools import registry


def _usage(n: int = 10) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def _plan_json(steps: list[dict]) -> str:
    return json.dumps({"steps": steps})


def _compose(text: str = "Final reply.\nSources: notes.pdf p1") -> str:
    return text


def _patch_search(monkeypatch: pytest.MonkeyPatch, chunks: list[dict]) -> MagicMock:
    mock_search = MagicMock(return_value=chunks)
    monkeypatch.setitem(registry.TOOLS["search_notes"], "fn", mock_search)
    return mock_search


def test_get_harness_h3() -> None:
    assert isinstance(get_harness("h3"), H3PlannerExecutor)


def test_answer_requires_reply_type() -> None:
    with pytest.raises(TypeError):
        H3PlannerExecutor().answer("q?", run_id="h3-no-rt")  # type: ignore[call-arg]


def test_h3_valid_two_step_plan_runs_both_and_composes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "LoRA_addendum.pdf",
            "page": 4,
            "score": 0.9,
            "text": "LoRA uses low-rank updates.",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    mock_quiz = MagicMock(
        return_value={
            "id": "lora_01",
            "topic": "LoRA and PEFT",
            "question": "What is LoRA?",
            "options": ["a", "b", "c", "d"],
        }
    )
    monkeypatch.setitem(registry.TOOLS["make_quiz"], "fn", mock_quiz)

    plan = _plan_json(
        [
            {"tool": "search_notes", "args": {"query": "LoRA", "k": 2}},
            {"tool": "make_quiz", "args": {"topic": "LoRA and PEFT"}},
        ]
    )
    final = (
        "LoRA uses low-rank updates.\n"
        "Sources: LoRA_addendum.pdf p4"
    )
    mock_llm = MagicMock(
        side_effect=[(plan, _usage(5)), (final, _usage(7))]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    result = H3PlannerExecutor().answer(
        "What is LoRA?", run_id="test-h3-ok", reply_type="answer"
    )

    assert mock_llm.call_count == 2
    mock_search.assert_called_once_with(query="LoRA", k=2)
    mock_quiz.assert_called_once_with(topic="LoRA and PEFT")
    assert result["steps"] == 2
    assert result["tokens"] == 12
    assert result["retrieved"] == [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    assert result["cited_pages"] == [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    assert "LoRA uses low-rank updates." in result["answer"]


def test_h3_unknown_tool_skipped_valid_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "notes.pdf",
            "page": 1,
            "score": 0.8,
            "text": "A fact.",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    plan = _plan_json(
        [
            {"tool": "not_a_tool", "args": {"query": "x"}},
            {"tool": "search_notes", "args": {"query": "x", "k": 1}},
        ]
    )
    mock_llm = MagicMock(
        side_effect=[(plan, _usage(3)), (_compose("A fact.\nSources: notes.pdf p1"), _usage(4))]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    logged: list[dict] = []

    def fake_log(**kwargs):
        logged.append(kwargs)

    monkeypatch.setattr("src.harness.h3.trace.log", fake_log)

    result = H3PlannerExecutor().answer(
        "q?", run_id="test-h3-unknown", reply_type="answer"
    )

    assert mock_search.call_count == 1
    assert mock_llm.call_count == 2
    assert result["steps"] == 2
    assert "A fact." in result["answer"]

    plan_exec = next(e for e in logged if e.get("kind") == "plan_exec")
    data = plan_exec["data"]
    assert data["n_steps"] == 2
    assert data["invalid_steps"] == 1
    assert data["invalid_reasons"] == ["unknown_tool"]
    assert data["tools_used"] == ["search_notes"]


def test_h3_six_steps_truncated_to_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_search = _patch_search(monkeypatch, [])
    steps = [
        {"tool": "search_notes", "args": {"query": f"q{i}", "k": 1}}
        for i in range(6)
    ]
    plan = _plan_json(steps)
    mock_llm = MagicMock(
        side_effect=[(plan, _usage(1)), (_compose(), _usage(1))]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    logged: list[dict] = []
    monkeypatch.setattr(
        "src.harness.h3.trace.log",
        lambda **kwargs: logged.append(kwargs),
    )

    result = H3PlannerExecutor().answer(
        "q?", run_id="test-h3-trunc", reply_type="answer"
    )

    assert mock_llm.call_count == 2
    assert mock_search.call_count == MAX_PLAN_STEPS
    assert result["steps"] == 2

    data = next(e for e in logged if e.get("kind") == "plan_exec")["data"]
    assert data["n_steps"] == MAX_PLAN_STEPS
    assert data["invalid_steps"] == 2
    assert data["invalid_reasons"] == ["truncated", "truncated"]
    assert data["tools_used"] == ["search_notes"] * MAX_PLAN_STEPS


def test_h3_malformed_json_zero_steps_still_composes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_search = _patch_search(monkeypatch, [])
    mock_llm = MagicMock(
        side_effect=[
            ("not json at all {", _usage(2)),
            (_compose("No tools.\nSources:"), _usage(3)),
        ]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    logged: list[dict] = []
    monkeypatch.setattr(
        "src.harness.h3.trace.log",
        lambda **kwargs: logged.append(kwargs),
    )

    result = H3PlannerExecutor().answer(
        "q?", run_id="test-h3-bad-json", reply_type="answer"
    )

    assert mock_llm.call_count == 2
    assert mock_search.call_count == 0
    assert result["steps"] == 2

    data = next(e for e in logged if e.get("kind") == "plan_exec")["data"]
    assert data["n_steps"] == 0
    assert data["invalid_steps"] == 1
    assert data["invalid_reasons"] == ["malformed_json"]
    assert data["tools_used"] == []


def test_h3_plan_json_in_fences_is_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "LoRA_addendum.pdf",
            "page": 4,
            "score": 0.9,
            "text": "LoRA text",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)
    plan = (
        "Here is my plan:\n"
        "```json\n"
        + _plan_json(
            [{"tool": "search_notes", "args": {"query": "LoRA", "k": 2}}]
        )
        + "\n```\n"
        "Hope that helps."
    )
    mock_llm = MagicMock(
        side_effect=[
            (plan, _usage(3)),
            (_compose("LoRA fact.\nSources: LoRA_addendum.pdf p4"), _usage(4)),
        ]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    logged: list[dict] = []
    monkeypatch.setattr(
        "src.harness.h3.trace.log",
        lambda **kwargs: logged.append(kwargs),
    )

    result = H3PlannerExecutor().answer(
        "What is LoRA?", run_id="test-h3-fence", reply_type="answer"
    )
    assert mock_search.call_count == 1
    assert "LoRA" in result["answer"]
    data = next(e for e in logged if e.get("kind") == "plan_exec")["data"]
    assert data["invalid_reasons"] == []
    assert data["n_steps"] == 1
    assert "malformed_json" not in data["invalid_reasons"]


def test_h3_plan_json_with_trailing_junk_is_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smoke-test style: valid object then ``[/s]`` / ``</other>`` noise."""
    mock_search = _patch_search(monkeypatch, [])
    body = _plan_json(
        [{"tool": "search_notes", "args": {"query": "memory", "k": 3}}]
    )
    plan = body + "[/s]"
    mock_llm = MagicMock(
        side_effect=[
            (plan, _usage(2)),
            (_compose("Not found in the notes."), _usage(3)),
        ]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    logged: list[dict] = []
    monkeypatch.setattr(
        "src.harness.h3.trace.log",
        lambda **kwargs: logged.append(kwargs),
    )

    H3PlannerExecutor().answer("q?", run_id="test-h3-junk", reply_type="answer")
    assert mock_search.call_count == 1
    data = next(e for e in logged if e.get("kind") == "plan_exec")["data"]
    assert data["invalid_steps"] == 0
    assert data["n_steps"] == 1


def test_h3_tool_error_recorded_later_steps_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_search = MagicMock(side_effect=RuntimeError("search failed"))
    monkeypatch.setitem(registry.TOOLS["search_notes"], "fn", mock_search)

    mock_quiz = MagicMock(
        return_value={
            "id": "q1",
            "topic": "Agent memory",
            "question": "Q?",
            "options": ["a", "b", "c", "d"],
        }
    )
    monkeypatch.setitem(registry.TOOLS["make_quiz"], "fn", mock_quiz)

    plan = _plan_json(
        [
            {"tool": "search_notes", "args": {"query": "x", "k": 1}},
            {"tool": "make_quiz", "args": {"topic": "Agent memory"}},
        ]
    )
    compose_snapshots: list[list[dict]] = []
    replies = iter(
        [
            (plan, _usage(2)),
            (_compose("Recovered via quiz."), _usage(3)),
        ]
    )

    def fake_llm(messages: list, run_id: str = "default"):
        compose_snapshots.append(list(messages))
        return next(replies)

    monkeypatch.setattr("src.harness.h3.llm_with_usage", fake_llm)

    result = H3PlannerExecutor().answer(
        "q?", run_id="test-h3-tool-err", reply_type="answer"
    )

    assert mock_search.call_count == 1
    mock_quiz.assert_called_once()
    assert result["steps"] == 2
    # Compose prompt should include the error and the quiz result.
    compose_user = compose_snapshots[1][-1]["content"]
    assert "search failed" in compose_user
    assert "q1" in compose_user or "Agent memory" in compose_user


def test_h3_no_replanning_when_all_steps_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_search = MagicMock(side_effect=RuntimeError("boom"))
    monkeypatch.setitem(registry.TOOLS["search_notes"], "fn", mock_search)

    plan = _plan_json(
        [
            {"tool": "search_notes", "args": {"query": "a", "k": 1}},
            {"tool": "search_notes", "args": {"query": "b", "k": 1}},
        ]
    )
    mock_llm = MagicMock(
        side_effect=[
            (plan, _usage(1)),
            (_compose("Not found in the notes."), _usage(1)),
        ]
    )
    monkeypatch.setattr("src.harness.h3.llm_with_usage", mock_llm)

    result = H3PlannerExecutor().answer(
        "q?", run_id="test-h3-no-replan", reply_type="answer"
    )

    assert mock_llm.call_count == 2
    assert mock_search.call_count == 2
    assert result["steps"] == 2
    assert "Not found" in result["answer"]


def test_h3_no_memory_recall_consolidate_or_plan_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_recall = MagicMock(return_value=[])
    mock_consolidate = MagicMock()
    monkeypatch.setattr("src.memory.store.recall", mock_recall)
    monkeypatch.setattr("src.memory.consolidate.consolidate", mock_consolidate)

    h = H3PlannerExecutor()
    assert "plan_review" not in h.tools
    assert not hasattr(h, "forgetting")
    assert not hasattr(h, "planner")
    assert not hasattr(h, "memory")

    h.start_session("ali", "Ali", day=1)
    mock_recall.assert_not_called()

    monkeypatch.setattr(
        "src.harness.h3.llm_with_usage",
        MagicMock(
            side_effect=[
                (_plan_json([]), _usage(1)),
                ("Topics: LoRA and PEFT; Agent memory; BPE tokenization", _usage(1)),
            ]
        ),
    )
    h.answer("Plan 3 topics.", run_id="test-h3-no-mem", reply_type="plan")
    h.end_session()

    mock_recall.assert_not_called()
    mock_consolidate.assert_not_called()
    assert "plan_review" not in h.tools
