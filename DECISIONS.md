# Decisions
2026-11-01 LLM = Groq, model qwen/qwen3.8-27b, temperature 0, via OpenAI-compatible endpoint.
  Why: free tier, simple API. May switch to Gemini BEFORE experiments; all harnesses must use one model.
2026-11-01 No agent frameworks (LangChain/LangGraph). Why: course requires core coding.
2026-11-01 LLM_BASE_URL is the API root (…/openai/v1); code appends /chat/completions. Model: qwen/qwen3.8-27b on Groq.
2026-11-02 pdfplumber x_tolerance=1.5 + drop single-char watermark lines.
  Why: glued words broke retrieval. rag_eval 7/10 -> 9/10; glued tokens now 0.08%.
  Known issue: answers inside tables (harness_part1 p5) retrieve weakly.
2026-11-14 Switched LLM to Gemini (<model name>) via OpenAI-compatible endpoint, temperature 0.
  Why: Groq free tier OTPM limit (1000/min) too low for experiments. All harness runs from now use Gemini only.
2026-11-14 Quiz bank: 43 questions, 9 topics. BPE, Decoder-only, Pretraining generated with Groq qwen; rest with Gemini.
  Validator dropped malformed JSON, truncated replies and wrong-page items.
  Hand-check: 43/43 checked against PDF text; 5 fixed (1 wrong answer option harness_03; 3 wrong pages contrastive_03, moe_05, reasoning_03; 1 explanation agent_04).
2026-11-14 429 handling: wait for the API's hint (Retry-After / "try again in Ns"), max 60s; never retry "Request too large".
2026-11-14 Simulated students: 8 scripted, named (dev: Ali, Sara, Hamza; held-out: Ayesha, Bilal, Fatima, Usman, Zainab), 3 weak topics each, learn/forget rates. No LLM, seeded. Held-out used only for the final run.
2026-11-15 Day simulator: each day = plan 3 topics -> quiz -> re-pick 2 topics from today's results -> 2 content questions (rag_eval) -> end session.
  Harness never sees correct_idx; grading only by grade_answer.
2026-11-15 Topic list shuffled per (seed, student, day), identical for all harnesses.
  Why: without it, H0 and H2 always picked the first 3 listed topics (position bias), so scores depended on list order, not on the harness.
2026-11-15 Gemini 3.5 Flash Lite free tier: 15 RPM, 500 RPD. LLM_MIN_INTERVAL_S=5 throttle.
  429: wait for retryDelay/Retry-After hint (max 60s); per-day quota is not retried.
  Empty replies are logged as llm_empty, retried once with double max_tokens on finish_reason=length, never cached.
2026-11-15 Measured cost (2 days, 3 dev students): H0 ~4 real calls per student-day, H2 ~9-10. H2 used ~8-11x the tokens of H0.
2026-11-15 Old results/raw cleared after the shuffle fix (they used the unshuffled order).
2026-11-15 Memory score = 1.0*cosine + 0.5*exp(-0.05*days) + 0.3*importance/10, top-4 recall.
  Consolidation = LLM JSON (validated) + rule-based episodic record per wrong answer (backup if LLM output is bad).
2026-11-15 Two-session test: H2 FAIL (no memory), H4 PASS (LoRA chosen on day 2). Same model, same prompt; only the harness changed.