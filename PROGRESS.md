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
- Step 8: forgetting — src/memory/forget.py (streak counters, merge near-duplicates + LLM/rule same-day, overwrite after OVERWRITE_SESSIONS correct, decay); H4(forgetting=True) calls forget after consolidate; simulate logs memory_size; tests/test_forget.py
- Step 8b: `outcome` column (`wrong`/`correct`/`neutral`) on memories; migrate+backfill old DBs; consolidate sets it at write time; merge keeps wrong-wins; overwrite selects by outcome
## Findings so far
- Without long-term memory, H0/H2 morning plans ignore the student (same topics for everyone).
- Within a session, H2 re-picks the topic answered wrong (short-term memory works).
- H2 costs ~8-11x the tokens of H0.
- Two-session test: H2 FAIL (0 memories, default topics on day 2); H4 PASS (LoRA chosen first on day 2). Same model and prompt; only the harness changed.
- Rule-based wrong-answer memories keep H4 useful even when consolidate LLM JSON is bad.
- One mistake produced two memories (LLM + rule-based): cosine ≈ 0.52 (< MERGE_SIM 0.85), so same-day LLM+rule merge is required; pure similarity merge would miss them.
- `recall` already updates `last_used_day` (confirmed; left unchanged).
- Text markers for weak/wrong were fragile (LLM "User failed a quiz…" has neither word); replaced by `outcome` schema field.
## Next
- Step 9: topic scores + review planner
## Known issues
- Table-heavy pages retrieve weakly (rag_eval miss: harness_part1 p5)
- Planning replies also contain a "Sources: Not found in the notes." line (harmless; topics parse fine; H5 checker to handle)
## Commands
- Tests: pytest -q
- Two-session demo: python -m experiments.two_session_demo --harness h2|h4
- Run harness: python -m experiments.run_harness --harness h0|h1|h2|h4 --students dev --seed 1 --days 2
