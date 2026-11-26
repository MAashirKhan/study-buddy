# Decisions
- 2026-11-01 LLM = Groq, model qwen/qwen3.8-27b, temperature 0, via OpenAI-compatible endpoint.
  Why: free tier, simple API. May switch to Gemini BEFORE experiments; all harnesses must use one model.
- 2026-11-01 No agent frameworks (LangChain/LangGraph). Why: course requires core coding.
- 2026-11-01 LLM_BASE_URL is the API root (…/openai/v1); code appends /chat/completions. Model: qwen/qwen3.8-27b on Groq.
- 2026-11-02 pdfplumber x_tolerance=1.5 + drop single-char watermark lines.
  Why: glued words broke retrieval. rag_eval 7/10 -> 9/10; glued tokens now 0.08%.
  Known issue: answers inside tables (harness_part1 p5) retrieve weakly.
- 2026-11-14 Switched LLM to Gemini 3.5 Flash Lite via OpenAI-compatible endpoint, temperature 0.
  Why: Groq free tier OTPM limit (1000/min) too low for experiments. All harness runs from now use Gemini only.
- 2026-11-14 Quiz bank: 43 questions, 9 topics. BPE, Decoder-only, Pretraining generated with Groq qwen; rest with Gemini.
  Validator dropped malformed JSON, truncated replies and wrong-page items.
  Hand-check: 43/43 checked against PDF text; 5 fixed (1 wrong answer option harness_03; 3 wrong pages contrastive_03, moe_05, reasoning_03; 1 explanation agent_04).
- 2026-11-14 429 handling: wait for the API's hint (Retry-After / "try again in Ns"), max 60s; never retry "Request too large".
- 2026-11-22 LLM transient retries: 429 + 500/502/503/504 + connection/timeout; max 4 attempts; waits 10s/30s/60s (max with Retry-After hint); log kind `llm_retry` (not cost). Never retry 400/401/403/404 or "Request too large".
- 2026-11-22 `run_student` calls `store.reset(student_id)` at start (memories + streaks + topic_scores). H4/H5 share one SQLite file; without this, H5 for ali would inherit H4's ali memories.
- 2026-11-22 `run_harness` is resumable: skip if `results/raw/{run_id}.jsonl` already has ≥ N day lines; incomplete students restart from day 1 (memory reset via `run_student`). `--force` ignores existing raw files.

- 2026-11-14 Simulated students: 8 scripted, named (dev: Ali, Sara, Hamza; held-out: Ayesha, Bilal, Fatima, Usman, Zainab), 3 weak topics each, learn/forget rates. No LLM, seeded. Held-out used only for the final run.
- 2026-11-15 Day simulator: each day = plan 3 topics -> quiz -> re-pick 2 topics from today's results -> 2 content questions (rag_eval) -> end session.
  Harness never sees correct_idx; grading only by grade_answer.
- 2026-11-15 Topic list shuffled per (seed, student, day), identical for all harnesses.
  Why: without it, H0 and H2 always picked the first 3 listed topics (position bias), so scores depended on list order, not on the harness.
- 2026-11-15 Gemini 3.5 Flash Lite free tier: 15 RPM, 500 RPD. LLM_MIN_INTERVAL_S=5 throttle.
  429: wait for retryDelay/Retry-After hint (max 60s); per-day quota is not retried.
  Empty replies are logged as llm_empty, retried once with double max_tokens on finish_reason=length, never cached.
- 2026-11-15 Measured cost (2 days, 3 dev students): H0 ~4 real calls per student-day, H2 ~9-10. H2 used ~8-11x the tokens of H0.
- 2026-11-15 Old results/raw cleared after the shuffle fix (they used the unshuffled order).
- 2026-11-15 Memory score = 1.0*cosine + 0.5*exp(-0.05*days) + 0.3*importance/10, top-4 recall.
  Consolidation = LLM JSON (validated) + rule-based episodic record per wrong answer (backup if LLM output is bad).
- 2026-11-15 Two-session test: H2 FAIL (no memory), H4 PASS (LoRA chosen on day 2). Same model, same prompt; only the harness changed.
- 2026-11-17 Forgetting (src/memory/forget.py), called from H4.end_session right after consolidate; no LLM.
  Order: update correct-session streaks -> (a) merge -> (b) overwrite stale -> (c) decay. Logged as trace kind "forget".
  H4(forgetting=True) flag; forgetting=False skips it (for the ablation).
- 2026-11-17 Decay: delete if age >= 3 days and 0.5*exp(-0.25*(today - last_used_day)) + 0.3*importance/10 < 0.30.
  Why 0.25 (not 0.05): with 0.05 nothing decays inside a 7-day simulation (importance 5 needs ~24 days), so forgetting would be dead code and the ablation would show no effect.
  With 0.25: importance 3 decays after ~4 unused days, importance 5 after ~5, importance 8+ survives the week.
  Note: recall scoring still uses exp(-0.05*days); the two rates are separate on purpose (recall ranking vs deletion).
  Recall already updates last_used_day, so memories in use do not decay.
- 2026-11-17 Merge: same student/type/topic with cosine > 0.85, OR same day where one record is rule-based and one LLM-based.
  Why: the real LLM+rule pair for one mistake had cosine 0.516 (MiniLM), so similarity alone never merged it.
  Kept record: newest text (tie-break highest id), max importance, summed count, max last_used_day; outcome "wrong" wins.
  Result: LLM+rule duplicate 2 -> 1 in the two-session demo.
- 2026-11-17 Memory records have an outcome field (wrong | correct | neutral), set at write time without LLM:
  rule wrong-answer -> wrong; LLM consolidation -> from that topic's quiz results today; "now answers X correctly" -> correct.
  Why: text markers failed on LLM phrasing ("User failed a quiz on LoRA..." has neither "wrong" nor "weak").
  Old DBs: column added on connect, backfilled from text markers (only place markers remain).
- 2026-11-17 Overwrite: if a topic's outcome=="wrong" records exist and the topic was answered fully correct in >= 2 sessions since the last wrong answer,
  replace them with one semantic record "now answers {topic} correctly (was weak before)", importance 5.
  A session with any wrong answer on the topic resets the streak to 0. Streak table lives in the same DB as memory.
- 2026-11-17 simulate.py records memory_size per day (0 for harnesses without memory).
- 2026-11-17 Topic scores (src/planner.py): START 50, +10 correct, -15 wrong, clip 0-100, weak if < 50.
  Why: one wrong -> 35, one right -> 45 (still weak), two rights -> 55. Leaving "weak" needs 2 correct answers, consistent with the 2-session overwrite rule.
- 2026-11-17 Review stages: gaps 1/3/7 days; wrong -> stage 0, due tomorrow; stage advances at most once per topic per day.
  Why: two right answers in one session must not skip a review gap.
- 2026-11-17 Scores written only by grade_answer through a bound session (student_id/today never come from the LLM; no tool can set a score).
  Written for every harness (measurement); only planner harnesses read them. topic_scores lives in data/memory.sqlite and is cleared by store.reset.
- 2026-11-17 plan_review order: weak due (lowest score first) -> other due -> never seen (topics.json order) -> not due; ties by name.
  Tool is per harness instance via build_tools(planner=...) (H4 default False; H5 turns it on). Never mutate a shared TOOLS for this — that leaked across harnesses.
  Check: after day 1, Ali LoRA = 35, stage 0, due day 2; plan_review day 2 puts LoRA first (weak_due).
- 2026-11-23 plan_review order (diagnostic #1): weak_due → new (topics.json) → other due → not due.
  Why: non-weak due (scores 45–70) were crowding out never-seen scripted weak topics (Agent memory / LoRA stayed "new").
- 2026-11-23 H5 ablations via `--ablation`: base (all on); verification|memory|forgetting|planner turns that one flag off.
  Non-base only with `--harness h5`. `get_harness(..., ablation=)` / `run_student` build H5 accordingly; run_id embeds the name (`h5_memory_ali_seed1`).
- 2026-11-18 H5 = H4 + planner + code checker (no LLM judge): uncited_source, low_evidence, bad_topics_line. One retry with WHAT/WHY/FIX, then fallback (answer -> "Not found in the notes.", plan -> plan_review topics).
  Flags verification/memory/forgetting/planner (all default True) for the Step 13 ablations.
- 2026-11-18 MIN_RETRIEVAL_SCORE = 0.30. rag_eval top-1 scores 0.42–0.65 (min 0.4203); off-topic (Peru, sourdough, FIFA) max 0.1768. No search this turn = score 0.
  Open: near-topic questions not in the notes (e.g. PPO clip ratio) not yet tested; check in the diagnostic loop.
- 2026-11-18 Guardrails in code: search_notes k clamped to <= 6 (guardrail trace), max_steps 6, notes wrapped in <notes> with tag escaping.
- 2026-11-18 reply_type is a required keyword argument (plan | answer | other) on every harness; no default.
  Why: with default "answer", two_session_demo checked the day-2 PLAN as an answer -> low_evidence -> one wasted retry, and the model cited 3 pages only to satisfy the checker. Found in the real run's trace, not by unit tests.
- 2026-11-18 Check trace records first_label and final_label (needed for the execution report).
- 2026-11-18 Same-day LLM+rule merge always keeps the LLM text (richer detail), regardless of insert/id order; outcome still wrong-wins.
  Why: kept text depended on write order, so H4 got the rule text (LoRA 3rd) and H5 the LLM text (LoRA 1st) — a confound in the harness comparison. After the fix both recall the same memory and both put LoRA 1st.
- 2026-11-18 H3 = planner-executor (P9): one PLAN call returning JSON {"steps": [...]} (MAX_PLAN_STEPS = 4), steps executed in code, one COMPOSE call. Exactly 2 LLM calls per answer, no replanning.
  Invalid steps (unknown tool, bad args, beyond 4) are skipped and counted, never repaired by the LLM; malformed JSON = 0 steps, invalid_steps = 1; tool exceptions recorded and execution continues.
  Same tools and short-term chat as H2; no long-term memory, no plan_review, no checker, no <notes> wrapper (keeps the comparison clean).
  Trace kind "plan_exec": {reply_type, n_steps, invalid_steps, invalid_reasons, tools_used}.
- 2026-11-18 Each harness instance owns its tool set via build_tools(planner=...); the global set_planner_tools was deleted.
  Why: it mutated a shared TOOLS dict, so the last harness constructed decided for all (H5 built before H3 lost plan_review silently). A test (test_h3.py) had worked around it instead of exposing it. Covered by tests/test_tool_isolation.py.
- 2026-11-18 Tests must not write real traces/cache: autouse conftest points TRACES_DIR and llm.CACHE_PATH at tmp_path.
  Real paths: traces/{run_id}.jsonl and data/cache.sqlite.
  Why: 297 test lines (traces/test-*.jsonl) sat next to real traces and would have entered Step 12 metrics; those files were deleted.
- 2026-11-18 Cost in metrics = every kind "llm" trace line (cache hit or miss); harness cost must not depend on cache state. Separate `api_calls_per_day` = cache_hit false only (quota). Other kinds (e.g. plan_exec) may carry tokens; never sum those. Cache stores usage_json so hits keep original token counts.
- 2026-11-22 H1/H2 Sources prompts must use real filename examples — angle-bracket `<pdf> p<page>` placeholders were copied literally and zeroed grounded_answers for H1.
- 2026-11-22 H3 plan parse extracts the first JSON object (fences / trailing junk like `[/s]`); only truly unparseable plans stay malformed_json.
- 2026-11-21 run_id = `{harness}_{ablation}_{student}_seed{seed}` (ablation default `base`). No hostname in run_id — same run on two machines must collide visibly. `host` is a metadata field on each day line. Same run_id names `results/raw/` and `traces/` files. Duplicate run_id across input trees (or multi-host day lines in one file) raises; never merge silently.
- 2026-11-21 Metrics ground truth from simulator day lines only (not harness scores/memory). weak_topic_focus = fraction of round1_topics on days 2..N in that day's weak_topics_at_start. weak_fixed = day-1 weak topics absent from last-day snapshot.weak. memory_recall needs H4/H5 `kind=recall` traces (`topics`, `n`); fraction of days 2..N where a recalled topic is in weak_topics_at_start; 0 without memory.
- 2026-11-25 Quiz bank recycle in simulator only: when `make_quiz` returns "all excluded" for a topic, clear that topic's ids from `seen_ids` and retry once (new cycle for that topic). Day lines log `quiz_recycled` and `quiz_slots_skipped`. Eval fix, not a harness diagnostic; applies to all harnesses. No change to `make_quiz` or harness code.- 27 Nov: diagnostic #2 (H5 plan must follow plan_review) dropped for time. Only dev-tuned change in frozen code = diagnostic #1. LLM overriding plan_review with recalled memories is reported as an observed finding.
- post-freeze crash fix (rule 12): bad tool args no longer crash H2/H4. Bind with `inspect.signature(fn).bind(**args)` before the call; on TypeError return an error observation and log `kind=bad_tool_args` (no rename/alias of kwargs). Same guard in H5; H3 already caught tool exceptions.
