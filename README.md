# Study Buddy

AI tutor agent (AI4015 course project). See `AGENTS.md` for hard rules and layout.

## Demo UI

Interactive Streamlit front-end over the frozen harnesses (H5 / H4 / H2). Uses a separate memory database (`data/ui_memory.sqlite`) so experiment runs are untouched.

### How to run

From the repo root (with `.env` set and the project venv active):

```bash
streamlit run app/streamlit_app.py
```

### Demo script (2 sessions)

1. Pick **H5** (or **H4**) and a dev student (e.g. Ali).
2. **Day 1:** ask a course question in chat, then click **Quiz me**, submit a **wrong** answer.
3. Click **End session → New day**.
4. **Day 2:** the proactive opener should plan the topic you got wrong (**PASS**).
5. Switch to **H2**, click **Reset student**, and repeat steps 2–4. H2’s Day-2 plan does **not** mention the missed topic (**FAIL**).
