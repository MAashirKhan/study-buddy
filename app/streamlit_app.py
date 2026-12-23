"""Study Buddy demo UI — Streamlit front-end over frozen harnesses.

Uses a separate memory DB via ``store.set_db_path`` so experiment data is untouched.
Run from the repo root: ``streamlit run app/streamlit_app.py``
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from typing import Any

# Repo root on sys.path when launched as ``streamlit run app/streamlit_app.py``.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Point memory/planner at the UI DB before any store/_connect use.
from src.memory import store as store_mod

UI_MEMORY_DB = Path("data/ui_memory.sqlite")
store_mod.set_db_path(UI_MEMORY_DB)

import streamlit as st

from src.config import MODEL
from src.harness import get_harness
from src.memory.store import all_records
from src.memory.store import reset as reset_student_memory
from src.planner import (
    START_SCORE,
    WEAK_THRESHOLD,
    get_topic_state,
    knowledge_map,
    plan_review,
)
from src.students import load_students
from src.tools.quiz import grade_answer, make_quiz

HARNESS_OPTIONS = ("h5", "h4", "h2")
MEMORY_HARNESSES = frozenset({"h4", "h5"})
PLAN_PROMPT = "Plan today's review for me"
CHAT_HEIGHT = 520
MEMORY_HEIGHT = 200

HARNESS_BLURBS: dict[str, str] = {
    "h5": "Memory + code planner + verify-retry",
    "h4": "Tool loop + long-term memory",
    "h2": "Tool loop, no long-term memory",
}

REASON_HELP: dict[str, str] = {
    "weak_due": "weak_due: you got this wrong and it is due today",
    "new": "new: this topic has not been tested yet",
    "due": "due: this topic is scheduled for review today",
    "fill": "fill: not due today; added to fill the review list",
}

_SOURCE_ENTRY = re.compile(r"^(.+?)\s+p(\d+)$", re.IGNORECASE)

APP_CSS = """
<style>
#MainMenu { visibility: hidden; }
header [data-testid="stToolbar"] { visibility: hidden; display: none; }
[data-testid="stAppDeployButton"],
.stDeployButton,
button[kind="header"] { display: none !important; }

.block-container {
  padding-top: 1.1rem;
  padding-bottom: 1.5rem;
  max-width: 1280px;
}

[data-testid="stHeader"] { background: transparent; }

.sb-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin: 0 0 1.1rem 0;
  padding: 0.85rem 1.1rem;
  background: #FFFFFF;
  border: 1px solid #E5E7EB;
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
}
.sb-title {
  font-size: 1.45rem;
  font-weight: 700;
  color: #1F2937;
  line-height: 1.2;
}
.sb-sub {
  margin-top: 0.2rem;
  font-size: 0.9rem;
  color: #6B7280;
}
.sb-pill {
  flex-shrink: 0;
  text-align: right;
  padding: 0.45rem 0.9rem;
  background: #EEF2FF;
  border: 1px solid #C7D2FE;
  border-radius: 999px;
}
.sb-pill-name {
  display: block;
  font-weight: 700;
  color: #4F46E5;
  font-size: 0.85rem;
  letter-spacing: 0.04em;
}
.sb-pill-desc {
  display: block;
  font-size: 0.75rem;
  color: #4338CA;
}

.sb-section {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #6B7280;
  margin: 0.85rem 0 0.35rem 0;
}
.sb-day {
  font-size: 2.6rem;
  font-weight: 700;
  line-height: 1;
  color: #1F2937;
  margin: 0.15rem 0 0.75rem 0;
}
.sb-footer {
  margin-top: 1.4rem;
  font-size: 0.75rem;
  color: #9CA3AF;
  line-height: 1.45;
}

.panel-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #6B7280;
  margin: 0 0 0.4rem 0;
}
.panel-title {
  font-size: 1.15rem;
  font-weight: 700;
  color: #1F2937;
  margin: 0 0 0.75rem 0;
}

.sb-card, .opener-card, .info-card, .quiz-card {
  background: #FFFFFF;
  border: 1px solid #E5E7EB;
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
  padding: 0.9rem 1rem;
  margin-bottom: 0.75rem;
}
.opener-card {
  background: #F8FAFF;
  border-color: #C7D2FE;
}
.opener-title {
  font-weight: 700;
  font-size: 0.98rem;
  color: #1F2937;
  margin-bottom: 0.55rem;
}
.info-card {
  background: #F6F7FB;
  color: #374151;
  font-size: 0.92rem;
}
.empty-hint {
  color: #9CA3AF;
  font-size: 0.92rem;
  padding: 1.4rem 0.4rem;
}

.chip-row, .src-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin: 0.25rem 0 0.55rem 0;
}
.chip, .src-chip {
  display: inline-block;
  padding: 0.18rem 0.65rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: #EEF2FF;
  color: #3730A3;
  border: 1px solid #C7D2FE;
}
.src-chip {
  background: #F3F4F6;
  color: #374151;
  border-color: #E5E7EB;
  font-weight: 500;
}
.src-chip-muted {
  background: #F9FAFB;
  color: #6B7280;
}

.km-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin: 0.35rem 0 0.5rem 0;
}
.km-grid > * {
  min-width: 0;
}
.km-tile {
  border: 1px solid #E5E7EB;
  border-left-width: 4px;
  border-radius: 12px;
  padding: 8px;
  min-width: 0;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
.km-weak { background: #FEF2F2; border-left-color: #DC2626; }
.km-untested { background: #FFFBEB; border-left-color: #D97706; }
.km-known { background: #ECFDF5; border-left-color: #059669; }
.km-title {
  font-size: 12px;
  font-weight: 600;
  color: #1F2937;
  word-break: normal;
  overflow-wrap: normal;
  hyphens: auto;
  line-height: 1.3;
  margin-bottom: 0.4rem;
}
.km-star { color: #4F46E5; margin-left: 0.15rem; }
.km-bar {
  height: 4px;
  background: #E5E7EB;
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 0.35rem;
}
.km-fill { height: 100%; border-radius: 999px; }
.km-weak .km-fill { background: #DC2626; }
.km-untested .km-fill { background: #D97706; }
.km-known .km-fill { background: #059669; }
.km-meta {
  font-size: 0.72rem;
  color: #6B7280;
}
.km-legend {
  font-size: 0.78rem;
  color: #6B7280;
  margin: 0.15rem 0 0.85rem 0;
}

.review-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  padding: 0.4rem 0;
  border-bottom: 1px solid #F3F4F6;
}
.review-topic {
  font-size: 0.9rem;
  font-weight: 600;
  color: #1F2937;
  word-break: normal;
}
.badge {
  display: inline-block;
  padding: 0.12rem 0.5rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  cursor: help;
}
.badge-weak_due { background: #FEE2E2; color: #B91C1C; }
.badge-new { background: #DBEAFE; color: #1D4ED8; }
.badge-due { background: #FEF3C7; color: #B45309; }
.badge-fill { background: #F3F4F6; color: #4B5563; }

.mem-item {
  display: flex;
  gap: 0.55rem;
  align-items: flex-start;
  padding: 0.4rem 0;
  border-bottom: 1px solid #F3F4F6;
}
.mem-day {
  flex-shrink: 0;
  font-size: 0.7rem;
  font-weight: 700;
  color: #4F46E5;
  background: #EEF2FF;
  border-radius: 999px;
  padding: 0.12rem 0.45rem;
}
.mem-text {
  font-size: 0.82rem;
  color: #374151;
  line-height: 1.35;
  word-break: normal;
}

.stat-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin: 0 0 0.85rem 0;
}
.stat-card {
  background: #FFFFFF;
  border: 1px solid #E5E7EB;
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
  padding: 0.55rem 0.7rem;
  min-width: 0;
}
.stat-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #6B7280;
  margin-bottom: 0.2rem;
}
.stat-value {
  font-size: 1.35rem;
  font-weight: 700;
  color: #1F2937;
  line-height: 1.2;
}
div[data-testid="stChatMessage"] {
  border-radius: 12px;
}
.st-key-day-opener {
  background: #F8FAFF;
  border-color: #C7D2FE !important;
  border-radius: 12px;
}
section[data-testid="stSidebar"] {
  background: #F6F7FB;
}
</style>
"""

HEADER_HTML = """
<div class="sb-header">
  <div>
    <div class="sb-title">🎓 Study Buddy</div>
    <div class="sb-sub">An agentic tutor that remembers your mistakes and plans your reviews</div>
  </div>
  <div class="sb-pill">
    <span class="sb-pill-name">{harness}</span>
    <span class="sb-pill-desc">{blurb}</span>
  </div>
</div>
"""

DAY_HTML = """
<p class="sb-section">SESSION</p>
<p class="sb-day">Day {day}</p>
"""

FOOTER_HTML = """
<div class="sb-footer">
  {model}<br>
  temp 0 · cached calls are free<br>
  {db_path}
</div>
"""

OPENER_HEAD_HTML = """
<div class="opener-title">📅 Day {day} · Today's review</div>
{chips}
"""

CHIP_ROW_HTML = '<div class="chip-row">{chips}</div>'
CHIP_HTML = '<span class="chip">{label}</span>'
SRC_ROW_HTML = '<div class="src-row">{chips}</div>'
SRC_CHIP_HTML = '<span class="src-chip{muted}">{label}</span>'

GRID_HTML = '<div class="km-grid">{tiles}</div>'
TILE_HTML = """
<div class="km-tile km-{kind}">
  <div class="km-title" lang="en">{topic}{star}</div>
  <div class="km-bar"><div class="km-fill" style="width:{score}%"></div></div>
  <div class="km-meta">score {score} · stage {stage}</div>
</div>
"""
STAR_HTML = '<span class="km-star">✱</span>'
LEGEND_HTML = '<div class="km-legend">🔴 weak · 🟡 not tested · 🟢 known</div>'

REVIEW_ROW_HTML = """
<div class="review-row">
  <div class="review-topic">{topic}</div>
  <span class="badge badge-{reason}" title="{tooltip}">{reason}</span>
</div>
"""

MEMORY_ITEM_HTML = """
<div class="mem-item">
  <span class="mem-day">Day {day}</span>
  <span class="mem-text">{text}</span>
</div>
"""

INFO_CARD_HTML = (
    '<div class="info-card">🧠 No long-term memory. '
    "This harness forgets everything when the session ends.</div>"
)
EMPTY_HINT_HTML = (
    '<div class="empty-hint">Ask about anything in the course notes, '
    "or press Quiz me.</div>"
)
STAT_ROW_HTML = '<div class="stat-row">{cards}</div>'
STAT_CARD_HTML = """
<div class="stat-card">
  <div class="stat-label">{label}</div>
  <div class="stat-value">{value}</div>
</div>
"""
SETUP_LABEL_HTML = '<p class="sb-section">Setup</p>'
CHAT_LABEL_HTML = '<p class="panel-label">Chat</p>'
PANEL_TITLE_HTML = '<p class="panel-title">What the tutor knows</p>'


def _run_id(harness_name: str, student_id: str) -> str:
    return f"ui_{harness_name}_{student_id}"


def _slot_key(harness_name: str, student_id: str) -> str:
    return f"{harness_name}:{student_id}"


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _tile_kind(score: int) -> str:
    """Colour bucket from planner thresholds only (no new cutoffs)."""
    if score < WEAK_THRESHOLD:
        return "weak"
    if score == START_SCORE:
        return "untested"
    return "known"


def _chips_from_sources_rest(rest: str) -> list[str]:
    if not rest:
        return []
    chips: list[str] = []
    for part in rest.split(";"):
        entry = part.strip()
        if not entry:
            continue
        match = _SOURCE_ENTRY.match(entry)
        if match is None:
            chips.append(entry)
            continue
        pdf_name = Path(match.group(1).strip()).name
        chips.append(f"📄 {pdf_name} · p{match.group(2)}")
    return chips


def parse_sources(answer: str) -> tuple[str, list[str]]:
    """
    Split a trailing ``Sources: …`` line off the answer body.

    Returns ``(body, chip_labels)``. Chip labels are plain text for HTML escape.
    """
    text = str(answer or "").rstrip()
    if not text:
        return "", []
    lines = text.splitlines()
    last = lines[-1].strip()
    if not last.lower().startswith("sources:"):
        return text.strip(), []
    rest = last.split(":", 1)[1].strip()
    body = "\n".join(lines[:-1]).strip()
    return body, _chips_from_sources_rest(rest)


def _chips_from_cited(cited_pages: list[dict[str, Any]] | None) -> list[str]:
    if not cited_pages:
        return []
    chips: list[str] = []
    for item in cited_pages:
        pdf_name = Path(str(item.get("pdf", "?"))).name
        chips.append(f"📄 {pdf_name} · p{item.get('page', '?')}")
    return chips


def _parse_plan_topics(text: str) -> tuple[list[str], str]:
    """Pull topic names from a ``Topics: a; b; c`` line; return leftover body."""
    topics: list[str] = []
    leftover: list[str] = []
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("topics:"):
            raw = stripped.split(":", 1)[1]
            topics.extend(part.strip() for part in raw.split(";") if part.strip())
        elif stripped:
            leftover.append(line)
    return topics, "\n".join(leftover).strip()


def _source_chips_html(chips: list[str]) -> str:
    if not chips:
        return ""
    parts: list[str] = []
    for label in chips:
        muted = "" if label.startswith("📄") else " src-chip-muted"
        parts.append(SRC_CHIP_HTML.format(muted=muted, label=_escape(label)))
    return SRC_ROW_HTML.format(chips="".join(parts))


def _topic_chips_html(topics: list[str]) -> str:
    if not topics:
        return ""
    chips = "".join(CHIP_HTML.format(label=_escape(topic)) for topic in topics)
    return CHIP_ROW_HTML.format(chips=chips)


def _recent_memories(student_id: str, n: int = 5) -> list[dict[str, Any]]:
    records = all_records(student_id)
    records.sort(
        key=lambda r: (int(r.get("created_day", 0)), str(r.get("id", ""))),
        reverse=True,
    )
    return records[:n]


def get_harness_slot(harness_name: str, student: dict[str, Any]) -> dict[str, Any]:
    """Return (and lazily create) per-(harness, student) UI state."""
    if "slots" not in st.session_state:
        st.session_state.slots = {}

    key = _slot_key(harness_name, str(student["id"]))
    slots: dict[str, Any] = st.session_state.slots
    if key not in slots:
        slots[key] = {
            "harness": get_harness(harness_name),
            "day": 1,
            "messages": [],
            "asked_quiz_ids": [],
            "pending_quiz": None,
            "quiz_feedback": None,
            "session_started": False,
            "day_opened": False,
            "last_error": None,
        }
    return slots[key]


def _ensure_session(slot: dict[str, Any], harness_name: str, student: dict[str, Any]) -> None:
    if slot["session_started"]:
        return
    harness = slot["harness"]
    harness.start_session(
        str(student["id"]),
        str(student["name"]),
        int(slot["day"]),
        run_id=_run_id(harness_name, str(student["id"])),
    )
    slot["session_started"] = True


def _open_day_if_needed(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
) -> None:
    """First render of a student/day: proactive plan opener."""
    if slot["day_opened"]:
        return
    _ensure_session(slot, harness_name, student)
    harness = slot["harness"]
    run_id = _run_id(harness_name, str(student["id"]))
    try:
        result = harness.answer(
            PLAN_PROMPT,
            run_id=run_id,
            reply_type="plan",
        )
        answer = str(result.get("answer", "")).strip()
        slot["messages"].append(
            {
                "role": "assistant",
                "kind": "opener",
                "day": int(slot["day"]),
                "content": answer,
                "cited_pages": result.get("cited_pages") or [],
            }
        )
        slot["last_error"] = None
    except Exception as exc:  # noqa: BLE001 — keep UI alive on quota/network errors
        slot["last_error"] = str(exc)
    slot["day_opened"] = True


def _end_session_new_day(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
) -> None:
    _ensure_session(slot, harness_name, student)
    try:
        with st.spinner("Ending session (consolidate / forget)…"):
            slot["harness"].end_session()
        slot["last_error"] = None
    except Exception as exc:  # noqa: BLE001
        slot["last_error"] = str(exc)
        return
    slot["day"] = int(slot["day"]) + 1
    slot["messages"] = []
    slot["pending_quiz"] = None
    slot["quiz_feedback"] = None
    slot["session_started"] = False
    slot["day_opened"] = False


def _reset_student(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
) -> None:
    student_id = str(student["id"])
    reset_student_memory(student_id)
    slot["harness"] = get_harness(harness_name)
    slot["day"] = 1
    slot["messages"] = []
    slot["asked_quiz_ids"] = []
    slot["pending_quiz"] = None
    slot["quiz_feedback"] = None
    slot["session_started"] = False
    slot["day_opened"] = False
    slot["last_error"] = None


def inject_css() -> None:
    """Apply the demo stylesheet once per rerun."""
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_header(harness_name: str) -> None:
    """Product header with the active harness pill."""
    blurb = HARNESS_BLURBS.get(harness_name, "")
    st.markdown(
        HEADER_HTML.format(
            harness=_escape(harness_name.upper()),
            blurb=_escape(blurb),
        ),
        unsafe_allow_html=True,
    )


def render_sidebar(
    students: list[dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    st.sidebar.markdown(SETUP_LABEL_HTML, unsafe_allow_html=True)
    harness_name = st.sidebar.selectbox(
        "Harness",
        options=list(HARNESS_OPTIONS),
        index=0,
        format_func=lambda h: h.upper(),
    )
    names = [str(s["name"]) for s in students]
    name_to_student = {str(s["name"]): s for s in students}
    chosen_name = st.sidebar.selectbox("Student", options=names, index=0)
    student = name_to_student[chosen_name]

    slot = get_harness_slot(harness_name, student)

    st.sidebar.markdown(
        DAY_HTML.format(day=int(slot["day"])),
        unsafe_allow_html=True,
    )

    if st.sidebar.button(
        "End session → New day",
        type="primary",
        use_container_width=True,
    ):
        _end_session_new_day(slot, harness_name, student)
        st.rerun()

    if "reset_popover_n" not in st.session_state:
        st.session_state.reset_popover_n = 0
    with st.sidebar.popover(
        "Reset student",
        type="secondary",
        use_container_width=True,
        key=f"reset_popover_{int(st.session_state.reset_popover_n)}",
    ):
        st.markdown("Wipe this student's memory?")
        if st.button("Yes, wipe memory", key="confirm_reset_student"):
            _reset_student(slot, harness_name, student)
            st.session_state.reset_popover_n = int(st.session_state.reset_popover_n) + 1
            st.rerun()

    st.sidebar.markdown(
        FOOTER_HTML.format(
            model=_escape(MODEL),
            db_path=_escape(UI_MEMORY_DB.as_posix()),
        ),
        unsafe_allow_html=True,
    )
    return harness_name, student, slot


def render_opener(msg: dict[str, Any]) -> None:
    """Distinct card for the daily plan opener."""
    body, chips = parse_sources(str(msg.get("content", "")))
    if not chips:
        chips = _chips_from_cited(msg.get("cited_pages"))
    topics, rest = _parse_plan_topics(body)
    with st.container(border=True, key="day-opener"):
        st.markdown(
            OPENER_HEAD_HTML.format(
                day=int(msg.get("day", 1)),
                chips=_topic_chips_html(topics),
            ),
            unsafe_allow_html=True,
        )
        if rest:
            st.markdown(rest)
        chip_html = _source_chips_html(chips)
        if chip_html:
            st.markdown(chip_html, unsafe_allow_html=True)


def _render_message(msg: dict[str, Any]) -> None:
    if msg.get("kind") == "opener":
        render_opener(msg)
        return
    role = str(msg.get("role", "assistant"))
    avatar = "🧑‍🎓" if role == "user" else "🎓"
    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.markdown(str(msg.get("content", "")))
            return
        body, chips = parse_sources(str(msg.get("content", "")))
        if not chips:
            chips = _chips_from_cited(msg.get("cited_pages"))
        if body:
            st.markdown(body)
        chip_html = _source_chips_html(chips)
        if chip_html:
            st.markdown(chip_html, unsafe_allow_html=True)


def _answer_prompt(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
    prompt: str,
) -> None:
    run_id = _run_id(harness_name, str(student["id"]))
    try:
        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Thinking…"):
                result = slot["harness"].answer(
                    prompt,
                    run_id=run_id,
                    reply_type="answer",
                )
        slot["messages"].append(
            {
                "role": "assistant",
                "content": str(result.get("answer", "")),
                "cited_pages": result.get("cited_pages") or [],
            }
        )
        slot["last_error"] = None
    except Exception as exc:  # noqa: BLE001
        slot["last_error"] = str(exc)
        slot["messages"].append(
            {
                "role": "assistant",
                "content": "(No reply — see error above.)",
                "cited_pages": [],
            }
        )


def render_chat(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
) -> None:
    st.markdown(CHAT_LABEL_HTML, unsafe_allow_html=True)

    history = st.container(height=CHAT_HEIGHT)
    prompt = st.chat_input("Ask the tutor a question…")
    if prompt:
        _ensure_session(slot, harness_name, student)
        slot["messages"].append(
            {"role": "user", "content": prompt, "cited_pages": []}
        )

    with history:
        if not slot["day_opened"]:
            with st.spinner("Planning today's review…"):
                _open_day_if_needed(slot, harness_name, student)
            st.rerun()
        if slot.get("last_error"):
            st.error(slot["last_error"])
        if not slot["messages"]:
            st.markdown(EMPTY_HINT_HTML, unsafe_allow_html=True)
        for msg in slot["messages"]:
            _render_message(msg)
        if prompt:
            _answer_prompt(slot, harness_name, student, prompt)
            st.rerun()


def render_knowledge_grid(
    tiles: list[dict[str, Any]],
    review_topics: set[str],
) -> None:
    """Render the 3×3 knowledge map as one CSS-grid HTML block."""
    cells: list[str] = []
    for item in tiles:
        topic = str(item["topic"])
        score = max(0, min(100, int(item["score"])))
        kind = _tile_kind(score)
        star = STAR_HTML if topic in review_topics else ""
        cells.append(
            TILE_HTML.format(
                kind=kind,
                topic=_escape(topic),
                star=star,
                score=score,
                stage=int(item["stage"]),
            )
        )
    st.markdown(GRID_HTML.format(tiles="".join(cells)), unsafe_allow_html=True)
    st.markdown(LEGEND_HTML, unsafe_allow_html=True)


def render_review(review: list[dict[str, Any]]) -> None:
    st.markdown("#### Today's review")
    if not review:
        st.caption("No topics planned.")
        return
    rows: list[str] = []
    for item in review:
        reason = str(item["reason"])
        tooltip = REASON_HELP.get(reason, reason)
        rows.append(
            REVIEW_ROW_HTML.format(
                topic=_escape(item["topic"]),
                reason=_escape(reason),
                tooltip=_escape(tooltip),
            )
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_quiz(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
    review: list[dict[str, Any]],
) -> None:
    st.markdown("#### Quiz me")
    with st.container(border=True):
        if st.button("Quiz me", use_container_width=True, disabled=not review):
            topic = str(review[0]["topic"])
            public = make_quiz(topic, exclude_ids=list(slot["asked_quiz_ids"]))
            if "error" in public:
                st.warning(str(public["error"]))
            else:
                slot["pending_quiz"] = public
                slot["quiz_feedback"] = None
                st.rerun()

        pending = slot.get("pending_quiz")
        if pending:
            st.markdown(f"**Topic:** {pending['topic']}")
            st.markdown(f"**{pending['question']}**")
            options = list(pending["options"])
            choice = st.radio(
                "Options",
                options=options,
                index=None,
                key=f"quiz_radio_{pending['id']}",
                label_visibility="collapsed",
            )
            if st.button(
                "Submit",
                type="primary",
                key=f"quiz_submit_{pending['id']}",
                disabled=choice is None,
            ):
                if choice is None:
                    return
                chosen_idx = options.index(choice)
                _ensure_session(slot, harness_name, student)
                student_id = str(student["id"])
                topic = str(pending["topic"])
                before = int(get_topic_state(student_id, topic)["score"])
                graded = grade_answer(str(pending["id"]), chosen_idx)
                if "error" in graded:
                    st.error(str(graded["error"]))
                    return

                correct = bool(graded["correct"])
                explanation = str(graded["explanation"])
                topic = str(graded["topic"])
                after = int(get_topic_state(student_id, topic)["score"])
                score_change = None
                if not correct:
                    score_change = f"{topic}: score {before} → {after}"
                slot["quiz_feedback"] = {
                    "correct": correct,
                    "explanation": explanation,
                    "topic": topic,
                    "score_change": score_change,
                }
                slot["harness"].chat(
                    "user",
                    f"Quiz result: topic={topic}, correct={correct}. "
                    f"Explanation: {explanation}",
                )
                slot["asked_quiz_ids"].append(str(pending["id"]))
                slot["pending_quiz"] = None
                st.rerun()

        feedback = slot.get("quiz_feedback")
        if feedback:
            explanation = str(feedback["explanation"])
            if feedback["correct"]:
                st.success(f"✅ Correct — {explanation}")
            else:
                st.error(f"❌ Not quite — {explanation}")
            change = feedback.get("score_change")
            if change:
                st.caption(str(change))


def render_memories(student_id: str) -> None:
    st.markdown("#### Recent memories")
    recent = _recent_memories(student_id, n=5)
    with st.container(height=MEMORY_HEIGHT):
        if not recent:
            st.caption("No memories yet.")
            return
        items = "".join(
            MEMORY_ITEM_HTML.format(
                day=int(rec.get("created_day", 0)),
                text=_escape(rec.get("text", "")),
            )
            for rec in recent
        )
        st.markdown(items, unsafe_allow_html=True)


def render_knowledge_panel(
    slot: dict[str, Any],
    harness_name: str,
    student: dict[str, Any],
) -> None:
    st.markdown(PANEL_TITLE_HTML, unsafe_allow_html=True)
    student_id = str(student["id"])
    day = int(slot["day"])
    review = plan_review(student_id, day, n=3)

    if harness_name not in MEMORY_HARNESSES:
        st.markdown(INFO_CARD_HTML, unsafe_allow_html=True)
        render_quiz(slot, harness_name, student, review)
        return

    tiles = knowledge_map(student_id)
    weak_n = sum(1 for item in tiles if int(item["score"]) < WEAK_THRESHOLD)
    mastered_n = sum(1 for item in tiles if int(item["score"]) > START_SCORE)
    memory_n = len(all_records(student_id))

    cards = "".join(
        STAT_CARD_HTML.format(label=_escape(label), value=int(value))
        for label, value in (
            ("WEAK", weak_n),
            ("KNOWN", mastered_n),
            ("MEMORIES", memory_n),
        )
    )
    st.markdown(STAT_ROW_HTML.format(cards=cards), unsafe_allow_html=True)

    st.markdown("#### Knowledge map")
    review_topics = {str(item["topic"]) for item in review}
    render_knowledge_grid(tiles, review_topics)

    render_review(review)
    render_quiz(slot, harness_name, student, review)
    render_memories(student_id)


def main() -> None:
    st.set_page_config(
        page_title="Study Buddy",
        page_icon="🎓",
        layout="wide",
    )
    inject_css()

    students = load_students("dev")
    if not students:
        st.error("No dev students found in data/students.json.")
        return

    harness_name, student, slot = render_sidebar(students)
    render_header(harness_name)

    col_chat, col_know = st.columns([3, 2], gap="large")
    with col_chat:
        render_chat(slot, harness_name, student)
    with col_know:
        render_knowledge_panel(slot, harness_name, student)


if __name__ == "__main__":
    main()
