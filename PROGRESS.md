# Progress
## Done
- Step 0: setup (venv, packages, folders, .env)
- Step 1: llm.py with cache + trace (config, trace, llm, tests)
- Step 2: ingest + search_notes, rag_eval 9/10
- Step 3: H0 (single call) and H1 (retrieve-then-answer); parse_pages; get_harness; experiments/ask.py; tests/test_harness.py
- Step 4: H2 tool loop — tools/registry (search_notes), harness/parser, H2ToolLoop (max 6 steps), get_harness("h2"), tests/test_h2.py
- Step 5: topics.json, quiz bank (43 Qs, hand-checked), make_quiz / grade_answer; LLM switched to Gemini
- Step 6a: simulated students — src/students.py (load_students, Student answer/review/end_day), tests/test_students.py
- Step 6b: day simulator — Harness session API (start_session/chat/end_session + history in answer); src/simulate.py (parse_topics, run_student, seeded topic shuffle); experiments/run_harness.py; tests/test_simulate.py
- Step 7: long-term memory + H4 — store (SQLite + vectors, score/recall), consolidate (LLM JSON + rule-based wrong answers), H4ToolLoopMemory, two_session_demo, tests/test_memory.py
- Step 8: forgetting — src/memory/forget.py (streak counters, merge near-duplicates + LLM/rule same-day, overwrite after OVERWRITE_SESSIONS correct, decay with DECAY_RATE 0.25); H4(forgetting=True) calls forget after consolidate; simulate logs memory_size; tests/test_forget.py
  Result: LLM+rule duplicate 2 -> 1; two-session demo still PASS.
- Step 8b: `outcome` column (`wrong`/`correct`/`neutral`) on memories; migrate+backfill old DBs; consolidate sets it at write time; merge keeps wrong-wins; overwrite selects by outcome
- Step 9: topic scores + review planner — src/planner.py (topic_scores in memory.sqlite, record_result, plan_review, knowledge_map); grade_answer → record_result via session bind; plan_review tool only when planner=True; store.reset clears topic_scores; tests/test_planner.py
  Result: after day 1, Ali LoRA = 35, stage 0, due day 2; plan_review on day 2 returns LoRA first (weak_due). H4 demo still PASS. Tests: 95 passing.
- Step 10: H5 verified harness — src/checker.py (uncited_source / low_evidence / bad_topics_line; MIN_RETRIEVAL_SCORE=0.30); src/harness/h5.py (verify → one retry → fallback; k≤6 guardrail; `<notes>` wrapper); flags verification/memory/forgetting/planner; registered in get_harness/run_harness/simulate/two_session_demo; tests/test_checker.py + tests/test_h5.py
- Step 10b: `reply_type` is required keyword-only on every harness.answer (no default); two_session_demo/ask/simulate pass it explicitly; check trace records first_label + final_label
- Step 10c: same-day LLM+rule merge always keeps the LLM text (insert order no longer matters)
  Result: H4 and H5 recall the identical memory; both demos PASS with LoRA first; H5 plan check passes first try (no retry). Tests: 112 passing.
- Step 11: H3 planner-executor — src/harness/h3.py (one JSON plan ≤4 steps, code executor skips/counts invalid steps, one compose call; no replanning; no memory/plan_review/checker/notes wrapper); plan_exec trace; registered in get_harness/run_harness/simulate/two_session_demo; tests/test_h3.py
  Result: two-session demo h3 FAIL as expected (0 memories, default topics); h5 still PASS.
- Step 11b: per-instance tools via `build_tools(planner=...)` (deleted global `set_planner_tools`); autouse conftest redirects `traces/` + `data/cache.sqlite` to tmp_path; tests/test_tool_isolation.py; old traces/test-*.jsonl deleted
  Result: test-trace count unchanged after pytest (no leaks). Tests: 123 passing.
## Findings so far
- Without long-term memory, H0/H2/H3 morning plans ignore the student (same topics for everyone).
- Within a session, H2 re-picks the topic answered wrong (short-term memory works).
- H2 costs ~8-11x the tokens of H0. H3 is fixed at 2 LLM calls per answer.
- Two-session test: H2 and H3 FAIL (0 memories, default topics on day 2); H4 and H5 PASS (LoRA chosen on day 2). Same model and prompt; only the harness changed.
- Rule-based wrong-answer memories keep H4 useful even when consolidate LLM JSON is bad.
- One mistake produced two memories (LLM + rule-based): cosine ≈ 0.52 (< MERGE_SIM 0.85), so same-day LLM+rule merge is required; pure similarity merge would miss them.
- `recall` already updates `last_used_day` (confirmed; left unchanged).
- Text markers for weak/wrong were fragile (LLM "User failed a quiz…" has neither word); replaced by `outcome` schema field.
- The first decay rate (0.05) would have deleted nothing in a 7-day run, making forgetting dead code; checking constants against the run length caught it.
- Topic scores update on every grade_answer (measurement); only planner-enabled harnesses expose plan_review to read them. LLM cannot set scores directly.
- H4's topic order depended on the memory text it recalled (rule text -> LoRA 3rd, LLM text -> LoRA 1st); the code planner ranks it 1st either way. Prioritisation is more reliable in code than in the prompt.
- Retrieval score calibration (search_notes top-1): rag_eval in-notes min ≈ 0.42 / max ≈ 0.65; off-topic max ≈ 0.18. MIN_RETRIEVAL_SCORE = 0.30 sits in the gap.
- A default argument hid a bug that 109 unit tests missed: plans were checked as answers, costing one extra LLM call per plan and making the model cite pages just to please the checker. Found only by reading the real run's trace.
- Memory text depended on write order, so two harnesses saw different memories for the same mistake: a hidden confound, fixed with a deterministic rule.
- H3 planned the day-2 review with 0 tool steps and returned default topics: without long-term memory, planning ahead adds no information.
- A module-level tool toggle meant the last harness constructed decided tools for all harnesses (H5 could silently lose plan_review); a test had papered over it. Shared mutable state is a harness-comparison hazard.
- Unit tests had written 297 trace lines into traces/ next to real runs; Step 12 metrics would have counted them.
- Step 12: metrics — `src/metrics.py` + `experiments/metrics.py` + `tests/test_metrics.py`
  Day lines: `results/raw/`; traces: `traces/`; CLI: `python -m experiments.metrics --raw results/raw --traces traces --out results`
  run_id = `{harness}_{ablation}_{student}_seed{seed}` (ablation default `base`); `host` on each day line (not in run_id).
  H4/H5 log `kind=recall` at session start. Duplicate run_id / multi-host day lines raise.
  Outputs: summary.csv, summary_by_harness.csv, execution_report.md
- Step 12b: LLM retries 503/5xx + connection/timeout (4 attempts, 10/30/60s, `llm_retry` traces); `run_student` resets per-student memory/streaks/scores at start
- Step 12c: `run_harness` resume — skip students with complete raw JSONL (`skip (complete)`); incomplete restart day 1; `--force` reruns all
- Step 12d: metrics smoke fixes — cost counts all llm lines + `api_calls_per_day`; citation basename/case/page norm; `bad_topics_line` from day-line format_failures; H3 JSON extract; H1/H2 Sources prompt; `experiments/inspect_run.py`
- Diagnostic #1: `plan_review` order weak_due → new → other due → not due (stop non-weak due from blocking never-seen weak topics)
- Ablation path: `--ablation` → H5 flags via `get_harness`/`run_student`; tests in `tests/test_ablation.py`
- Eval fix: quiz bank recycle in `src/simulate.py` only — exhausted topic clears its `seen_ids` and retries; day lines get `quiz_recycled` / `quiz_slots_skipped`. Applies to all harnesses (not a harness diagnostic).
- Post-freeze crash fix (rule 12): H2/H4/H5 bind tool args before call; bad kwargs → error observation + `bad_tool_args` trace (no crash, no alias). H3 unchanged (already catches tool exceptions). Metrics counts `bad_tool_args`.
## Next
- Final / held-out runs with ablations as needed
- Re-smoke H1 after Sources prompt fix if not already done
## Known issues
- Table-heavy pages retrieve weakly (rag_eval miss: harness_part1 p5)
- Planning replies also contain a "Sources: Not found in the notes." line (harmless; topics parse fine; H5 checker ignores it for plan)
- Near-topic questions not in the notes (e.g. PPO clip ratio) not yet tested against MIN_RETRIEVAL_SCORE 0.30
- Cursor shell is blocked; tests and demos are run manually
## Commands
- Tests: pytest -q
- Reset dev memory DB (after any schema change, before demos): rm data/memory.sqlite
- Two-session demo: python -m experiments.two_session_demo --harness h2|h3|h4|h5
- Check scores/plan: python -c "from src.planner import plan_review; [print(r) for r in plan_review('ali', 2)]"
- Check trace: grep -rhE '"kind": ?"(check|plan_exec)"' --include=*.jsonl . | tail -5
- Check no test traces leaked (must be 0): grep -rhE '"run_id": ?"test-' --include=*.jsonl . | wc -l
- Run harness: python -m experiments.run_harness --harness h0|h1|h2|h3|h4|h5 --students dev --seed 1 --days 2
- Metrics: python -m experiments.metrics --raw results/raw --traces traces --out results