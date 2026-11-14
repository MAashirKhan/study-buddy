# Progress
## Done
- Step 0: setup (venv, packages, folders, .env)
- Step 1: llm.py with cache + trace (config, trace, llm, tests)
- Step 2: ingest + search_notes, rag_eval 9/10
- Step 3: H0 (single call) and H1 (retrieve-then-answer); parse_pages; get_harness; experiments/ask.py; tests/test_harness.py
- Step 4: H2 tool loop — tools/registry (search_notes), harness/parser, H2ToolLoop (max 6 steps), get_harness("h2"), tests/test_h2.py
- Step 5: topics.json, quiz bank (43 Qs, hand-checked), make_quiz / grade_answer; LLM switched to Gemini
- Step 6a: simulated students — src/students.py (load_students, Student answer/review/end_day), tests/test_students.py
- Step 6b: day simulator — Harness session API (start_session/chat/end_session + history in answer); src/simulate.py (parse_topics, run_student); experiments/run_harness.py; tests/test_simulate.py
## Findings so far
- Without long-term memory, H0/H2 morning plans ignore the student (same topics for everyone).
- Within a session, H2 re-picks the topic answered wrong (short-term memory works).
- H2 costs ~8-11x the tokens of H0.
## Next
- Step 7: long-term memory + H4 (MVP: two-session test)
## Known issues
- Table-heavy pages retrieve weakly (rag_eval miss: harness_part1 p5)
- Free tier 500 RPD: full experiment needs ~9-10 days unless billing is enabled or scope is reduced