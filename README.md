# Automated Contamination Lab

**An autonomous benchmark-contamination experiment, as a service.** POST a research claim —
the system plans the experiment, generates contamination-checked eval items, fans out hundreds
of model calls in parallel, verifies every answer inside a Sandbox, bootstraps the statistics,
and returns a report plus a methods audit, all with a full provenance trace.

Live demo: `https://ademarteau--automated-research-web.us-east.modal.run`

Built for the MomenTUM Hackathon (Modal track). Ports the INFO298 eval harness — the same
methodology that ran on Kaggle/WSL, now agentic and serverless.

## Why this exists

Benchmark scores are unreliable when a model has trained on the generator that produced them.
Measuring that "home advantage" properly needs: fresh items deduplicated against the *actual*
training data, multiple puzzle generators, paired bootstrap statistics, and honest uncertainty
reporting. Doing it by hand takes hours. This automates the whole loop.

## Pipeline

```
claim ──▶ plan (LLM, Model API)
      ──▶ generate items  ─ countdown: tinyzero + reasoning_gym (+ optional agent-written
                          │   generator code, executed in a Sandbox)
                          └─ futoshiki: reasoning_gym + SynLogic cloned inside a Sandbox
             contamination gate: drop anything canonical-hash-matching the real training set
      ──▶ evaluate  items × models × prompt_versions × samples, parallel .starmap fan-out
      ──▶ score     parse + verify inside a throwaway Sandbox
      ──▶ analyze   paired bootstrap: G1/G2/G4/gold sets, generator gap, DiD, ranking flips
      ──▶ report    LLM report + independent methods-critic pass
      └─ artifacts  items/responses/scores.jsonl, spec, stats, plots, report, audit — on a Volume
```

## Modal surface used

| Piece | Modal primitive |
|---|---|
| 3 eval models + planner/report/critic | **Model APIs** (shared endpoints, pay-per-token, SSE streaming, 429 backoff, routing-affinity keys) |
| Scoring, SynLogic clone, agent-written generator | **Sandboxes** (untrusted/generated code, seeded at runtime, terminated after use) |
| `items × models × prompts` calls | **`.starmap` fan-out** — one container per model, bounded threads, `return_exceptions=True` |
| `countdown-rl-3b`, `synlogic-7b` (exposed models) | **vLLM on GPU** (`vllm_app.py`, scale-to-zero web servers — needs GPU access enabled) |
| Run artifacts + training-set hash cache | **Volume** (`research-runs`) |
| `POST /runs`, `GET /runs/{id}`, file serving, UI | **`@modal.asgi_app`** FastAPI |
| Proxy token, vLLM API key | **Secrets** |

## Layout

| File | Role |
|---|---|
| `app.py` | Orchestrator `run_experiment`, sandbox stages, FastAPI web app |
| `config.py` | Every setting: tasks, endpoints, spec defaults + hard caps |
| `modelapi.py` | OpenAI-compatible client; proxy-auth vs bearer-auth per endpoint |
| `analysis.py` | Paired bootstrap, item sets, generator gap, DiD, ranking flips |
| `vllm_app.py` | Self-hosted exposed models on GPU (deploy separately) |
| `gen_countdown.py`, `gen_futoshiki.py` | Generator adapters |
| `synlogic_driver.py`, `gen_driver.py`, `score_sandbox.py` | Scripts that run *inside* Sandboxes |
| `items.py`, `prompts.py`, `parse.py`, `verify.py`, `solve.py`, `training_sets.py` | Harness ports: canonical forms, prompts, parsers, checkers, solvers, dedup |
| `examples/showcase-run/` | Artifacts from a real run (report, audit, stats, plot) |

## Methodology notes

- **Contamination gate:** candidate items are canonicalized and hash-checked against the
  exposed model's actual training set — fresh draws that collide are dropped and counted
  (in Exp 1, ~40% of fresh 3-number draws were verbatim training rows).
- **Item sets:** `G1` = home generator in the training range (what a static benchmark sees);
  `G2` = home generator beyond it; `G4` = away generators; `gold` = G2+G4 pooled.
  `DiD` = the exposed model's generator gap minus each comparison model's — only computed
  when an `exposed` model is in the panel.
- **Paired bootstrap:** resample items within cells; a model's differences are paired across
  the same resampled items. Ranking flips report a bootstrap swap share, not a binary.
- **The critic is a first-class artifact:** the methods-critic pass sees parse/truncation
  rates and generation metadata, and flags threats (no exposed model, power, generator
  confounds) rather than letting the report overclaim.
- Every item carries seeds, generator commits, and provenance; every response logs raw text,
  token counts and finish reasons.

## Run it

```bash
# deploy (needs: modal auth, secrets `modal-proxy-token` and `vllm-api-key`,
# volumes `research-runs` + `exposed-models-hf-cache`)
modal deploy app.py

# optional: exposed models on GPU (requires GPU access on the workspace)
modal deploy vllm_app.py

# a run, smallest spec
modal run app.py --items 3
# or via the endpoint:
curl -X POST https://ademarteau--automated-research-web.us-east.modal.run/runs \
  -H 'Content-Type: application/json' \
  -d '{"claim": "Models trained on Countdown puzzles show inflated puzzle-benchmark scores"}'
# watch: GET /runs/{run_id} → artifacts at /runs/{run_id}/files/{name}
```

Spec overrides (any key of `DEFAULT_SPEC`): `{"task": "futoshiki", "sizes": [4,5],
"items_per_cell": 4, "models": [...]}` — hard caps in `SPEC_LIMITS` keep specs demo-sized.
