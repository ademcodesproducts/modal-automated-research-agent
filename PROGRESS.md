# Progress log — Automated Contamination Lab

Live notes on what Devin is doing. Newest at top.

## Status: pipeline running end-to-end smoke test

### Done

- [x] Modal workspace verified — client v1.7.0, profile `ademarteau`, env `main`
- [x] Proxy token `momentum-hackathon` created + allowed on `main`; stored as Modal secret `modal-proxy-token`
- [x] 3 shared Model API endpoints created (the eval panel):
  - `eval-deepseek-v41-flash` → `deepseek-ai/DeepSeek-V4.1-Flash-1017` (also the agent/planner model)
  - `eval-glm-flash` → `nvidia/GLM-5.3-Flash-NVFP4`
  - `eval-inkling` → `thinkingmachines/inkling-2-small`
- [x] Verified all 3 respond to `/v1/chat/completions` (reasoning models → always stream + generous max_tokens)
- [x] Ported harness modules: `items.py`, `prompts.py`, `parse.py`, `verify.py`, `solve.py`, `gen_countdown.py`
- [x] `modelapi.py` — SSE client, 429/5xx retry w/ `Retry-After`, affinity-key routing
- [x] `analysis.py` — paired bootstrap: item sets G1/G2/G4/gold, generator gap, DiD, ranking flips
- [x] `app.py` — Modal app: planner → generate → eval fan-out (per-model containers, 4 threads) → sandbox scoring → bootstrap → report+critic → FastAPI endpoint
- [x] Git: branch `feat/automated-research-app` pushed to GitHub, commits split by milestone

### Pipeline run in flight (run `961b8c6906e1`)

Observed so far:

- Planner (DeepSeek) produced a real spec + hypothesis + **agent-written generator code** (prime-heavy Countdown variant) — the "automated research" beat works
- Generation: **128 items, 25 dropped for matching the training set** (contamination check live), 815 unsolvable draws skipped (expected for uniform-draw TinyZero)
- Eval stage running: 128 items × 2 prompt versions × 3 models × 2 samples ≈ 1536 Model API calls

### Fixes landed during runs

- `fastapi[standard]` required explicitly in image for `fastapi_endpoint`
- Volume cache dir must be created before writing parquet
- Fan-out saturated per-model concurrency → restructured to one container per model, 4 threads inside
- Sandbox images can't use `add_local_file` from inside a running function → modules copied at runtime via `filesystem.write_text`
- Caller overrides now beat the planner's spec; `max_tokens` floored at 4096

### First full runs (working)

- Run `961b8c6906e1` (planner-chosen spec, reasoning_effort=high): 128 items / 1024 scored; DeepSeek batch hit the 1800s timeout → raised to 3600 + workers 6. Report honest: flagged no exposed model, empty DiD.
- Run `731b10c7d4d6` (lean spec, low effort): **all stages clean in ~3.5 min** — 48 items, 288 calls, 3 models scored, real accuracy tables + methods audit. Agent generator still failed on a `spec_from_file_location` misuse → fixed.
- Web endpoint verified: UI at `/`, status polling works, artifacts served from the Volume.

### Showcase run `01b97c9ec6a8` — everything works

~4.5 min end to end, zero errors:

- Planner (DeepSeek) wrote a novel prime-heavy generator; it ran inside a Sandbox (`returncode=0`, **24 solvable candidates** merged as a third "away" generator)
- 72 items × 3 models × 2 prompt versions = 432 calls, all scored in-sandbox
- **Real finding:** model rankings flip between G1 (training-range items) and the gold set — DeepSeek is last on G1 but first on gold. The widened away pool (agent items → G4 8 cells, gold 10) is what surfaced it
- Report + methods audit both substantive; audit correctly flags no exposed model → no DiD
- Plots render: accuracy-vs-size home/away with training range shaded

### Futoshiki task — done & verified (run `98dee09d9616` in flight)

- `gen_futoshiki.py` ported (SynLogic + Reasoning Gym adapters, native settings per cell)
- `synlogic_driver.py`: sandbox clones `MiniMax-AI/SynLogic` at runtime (git+numpy image), generates candidates, records the commit — verified: `synlogic@d8c527f`, 6/6 candidates on first try
- `training_sets.py`: per-task training-set dedup (Countdown parquet + SynLogic-Easy parquet)
- Planner is task-aware (countdown/futoshiki, per-task sizes/levels/generators clamping); UI has a task select
- Smoke run `2795ec5eba07` e2e clean — **and caught a real methods issue**: planner chose effort=high+4096 tokens → 46/48 synlogic responses truncated. `parse_status` now feeds the report+audit ctx so the critic can flag it; SSE decode fixed (utf-8)
- Run `98dee09d9616` (effort=low, 8192 tokens, sizes 4-6): 14 items, 84 scored, zero errors. Clean findings: gold-set accuracy drops with board size; ranking flip deepseek↔inkling (49% bootstrap share); truncation still saturates synlogic 6x6 (models can't finish within budget — a real difficulty signal, now visible in stats)

### Exposed models via vLLM — code done, **blocked on billing**

- `vllm_app.py` (app `exposed-models`): serves `philschmid/qwen-2.5-3b-r1-countdown` (revision-pinned, the real Countdown-exposed model) and `MiniMaxAI/SynLogic-7B` via vLLM on GPU, bearer-auth (`vllm-api-key` secret), scale-to-zero, HF cache volume
- `modelapi` supports per-endpoint auth; `analysis` resolves roles per task → real DiD once deployed
- **Blocker: workspace has no payment method — ALL GPU functions are rejected** (`Please add a payment method to use T4/L4 GPU functions`). Add a card at modal.com/settings, then `modal deploy vllm_app.py`
- Until deployed, exposed models are opt-in only (UI checkbox / `spec.models` override); default panel stays on the 3 shared endpoints so runs can't silently fail

### Open / next

- [x] Futoshiki via SynLogic-in-sandbox — working, real generator effect found (~0% on synlogic 4x4 vs ~100% on reasoning_gym — largely truncation-driven at effort=high; re-running at effort=low)
- [ ] User: add payment method → then `modal deploy vllm_app.py` → run with exposed models → DiD live
- [ ] Final showcase run with all fixes live

### UI v3 (non-technical-friendly) + deploy-propagation fix

- Rebuilt INDEX_HTML: plain-English hero, 6-stage step strip that lights up live, friendly status text (`EXPLAIN` map), stat chips, "Results at a glance" G1-vs-gold bar chart (`#glance`), `<details>` collapsibles for report/audit/plots, run list
- **Gotcha found**: `modal deploy` reported "no changes detected" while the site still served the old HTML — warm web containers keep serving the in-memory page. Fix: `modal app stop -y <app>` then `modal deploy` (fresh containers pick up the new code). Verify with `len(GET /)` matching the local INDEX_HTML
- Copied futoshiki run `98dee09d9616` artifacts (report, audit, stats, plots, spec) into `examples/futoshiki-run/`

### Open / next (updated)

- [ ] User: workspace `ademarteau` GPU enablement (ajhinh) or card → `modal deploy vllm_app.py` → 5-model run → real DiD
- [ ] Final showcase run with all fixes live
- [ ] Optional: verify new UI in browser
