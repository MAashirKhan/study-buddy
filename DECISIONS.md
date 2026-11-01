# Decisions
2026-11-01 LLM = Groq, model qwen/qwen3.8-27b, temperature 0, via OpenAI-compatible endpoint.
  Why: free tier, simple API. May switch to Gemini BEFORE experiments; all harnesses must use one model.
2026-11-01 No agent frameworks (LangChain/LangGraph). Why: course requires core coding.
2026-11-01 LLM_BASE_URL is the API root (…/openai/v1); code appends /chat/completions. Model: qwen/qwen3.8-27b on Groq.
2026-11-02 pdfplumber x_tolerance=1.5 + drop single-char watermark lines.
  Why: glued words broke retrieval. rag_eval 7/10 -> 9/10; glued tokens now 0.08%.
  Known issue: answers inside tables (harness_part1 p5) retrieve weakly.