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

### Open / next

- [ ] Agent-generator sandbox needs `verify.py` seeded too (fix committed; next run picks it up)
- [ ] `modal deploy` for a stable endpoint URL (dev URL only lives during `modal run`)
- [ ] Full-size run + report/audit review
- [ ] Stretch: dedicated endpoint hosting `philschmid/qwen-2.5-3b-r1-countdown` so the panel has a real "exposed" model and DiD is computable
- [ ] Stretch: Futoshiki (needs SynLogic clone inside sandbox)
