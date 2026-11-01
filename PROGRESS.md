# Progress
## Done
- Step 0: setup (venv, packages, folders, .env)
- Step 1: llm.py with cache + trace (config, trace, llm, tests)
- Step 2: RAG ingest + search (ingest.py, search.py, test_rag.py, rag_eval.py)
## Next
- Build `data/rag_eval.json`, run `python -m src.rag.ingest`, then `python experiments/rag_eval.py`
- Next harness / feature from the course plan
## Known issues
- `data/rag_eval.json` not present yet; eval script expects it
- Confirm `pytest -q` finishes under 5s locally (fake encoder + lazy MiniLM import)
