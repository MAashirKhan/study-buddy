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