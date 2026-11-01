# Progress
## Done
- Step 0: setup (venv, packages, folders, .env)
- Step 1: llm.py with cache + trace (config, trace, llm, tests)
- Step 2: ingest + search_notes, rag_eval 9/10
- Step 3: H0 (single call) and H1 (retrieve-then-answer); parse_pages; get_harness; experiments/ask.py; tests/test_harness.py
- Step 4: H2 tool loop — tools/registry (search_notes), harness/parser, H2ToolLoop (max 6 steps), get_harness("h2"), tests/test_h2.py
## Next
- Step 5: next harness (per course plan)
## Known issues
- Table-heavy pages retrieve weakly (rag_eval miss: harness_part1 p5)
