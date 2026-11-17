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
- Step 9: topic scores + review planner — src/planner.py (topic_scores in memory.sqlite, record_result, plan_review, knowledge_map); grade_answer → record_result via session bind; plan_review tool only when H4(planner=True); store.reset clears topic_scores; tests/test_planner.py
  Result: after day 1, Ali LoRA = 35, stage 0, due day 2; plan_review on day 2 returns LoRA first (weak_due). H4 demo still PASS. Tests: 95 passing.
## Findings so far
- Without long-term memory, H0/H2 morning plans ignore the student (same topics for everyone).
- Within a session, H2 re-picks the topic answered wrong (short-term memory works).
- H2 costs ~8-11x the tokens of H0.
- Two-session test: H2 FAIL (0 memories, default topics on day 2); H4 PASS (LoRA chosen on day 2). Same model and prompt; only the harness changed.
- Rule-based wrong-answer memories keep H4 useful even when consolidate LLM JSON is bad.
- One mistake produced two memories (LLM + rule-based): cosine ≈ 0.52 (< MERGE_SIM 0.85), so same-day LLM+rule merge is required; pure similarity merge would miss them.
- `recall` already updates `last_used_day` (confirmed; left unchanged).
- Text markers for weak/wrong were fragile (LLM "User failed a quiz…" has neither word); replaced by `outcome` schema field.
- The first decay rate (0.05) would have deleted nothing in a 7-day run, making forgetting dead code; checking constants against the run length caught it.
- Topic scores update on every grade_answer (measurement); only planner-enabled harnesses expose plan_review to read them. LLM cannot set scores directly.
- With one merged memory, H4's LLM listed LoRA 3rd; the code planner ranks it 1st. Prioritisation is more reliable in code than in the prompt.
## Next
- Step 10: H5 = H4 + memory + forgetting + planner=True + code checker (uncited_source, low_evidence, bad_topics_line), one retry, fallback (answer -> "Not found in the notes.", plan -> plan_review); guardrails (k <= 6, max_steps 6, notes wrapped as data); flags verification/memory/forgetting/planner for ablations
## Known issues
- Table-heavy pages retrieve weakly (rag_eval miss: harness_part1 p5)
- Planning replies also contain a "Sources: Not found in the notes." line (harmless; topics parse fine; H5 checker to ignore)
- Merge keeps the rule text, so the LLM's extra detail (e.g. "4x4 weight matrix W") is lost; acceptable for now (rule text is ground truth)
- Cursor shell is blocked; tests and demos are run manually
## Commands
- Tests: pytest -q
- Reset dev memory DB (after any schema change, before demos): rm data/memory.sqlite
- Two-session demo: python -m experiments.two_session_demo --harness h2|h4
- Check scores/plan: python -c "from src.planner import plan_review; [print(r) for r in plan_review('ali', 2)]"
- Run harness: python -m experiments.run_harness --harness h0|h1|h2|h4 --students dev --seed 1 --days 2