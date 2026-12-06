"""Automated contamination-evaluation research, on Modal.

POST a claim -> a Modal Function plans the experiment (Model API), generates
contamination-checked Countdown items, evaluates a panel of models in parallel through
Model APIs, parses and verifies every response inside a Sandbox, bootstraps the
statistics, and writes a report plus a methods audit. Every artifact lands on a Volume
under /runs/<run_id>/ with a full provenance trace.
"""

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("requests", "pandas", "numpy", "matplotlib", "pyarrow", "reasoning-gym",
                 "fastapi[standard]")
    .add_local_python_source("config", "items", "prompts", "parse", "verify", "solve",
                             "gen_countdown", "gen_futoshiki", "modelapi", "analysis",
                             "score_sandbox", "gen_driver", "synlogic_driver",
                             "training_sets")
)

# The scoring environment is deliberately separate: verification runs in a throwaway
# Sandbox, the same place untrusted (e.g. agent-written) generator code would run.
# Modules are copied in at runtime from the caller's filesystem — local_file mounts
# cannot be resolved from inside a running function.
sandbox_image = modal.Image.debian_slim(python_version="3.11")

# SynLogic is not on PyPI: its Futoshiki generator is cloned inside a Sandbox (untrusted
# third-party code, same isolation story as agent-written generators).
synlogic_sandbox_image = (modal.Image.debian_slim(python_version="3.11")
                          .apt_install("git").pip_install("numpy"))


def _seed_lab(sb, modules):
    from pathlib import Path

    sb.filesystem.make_directory("/lab")
    for mod in modules:
        src = Path(mod.__file__).read_text(encoding="utf-8")
        sb.filesystem.write_text(src, f"/lab/{mod.__name__}.py")

app = modal.App("automated-research")
runs_volume = modal.Volume.from_name("research-runs", create_if_missing=True)
proxy_secret = modal.Secret.from_name("modal-proxy-token")
vllm_secret = modal.Secret.from_name("vllm-api-key")
RUNS = "/runs"


# ---------------------------------------------------------------- eval fan-out


@app.function(image=image, secrets=[proxy_secret, vllm_secret], timeout=3600)
def evaluate_model_jobs(model, jobs):
    """All eval calls for one model, run in one container with bounded concurrency.

    Model API concurrency limits are per model per workspace, so each model gets its own
    container and a small thread pool; retries with backoff live inside modelapi.chat.
    """
    from concurrent.futures import ThreadPoolExecutor

    import modelapi
    import config

    ep = config.MODEL_ENDPOINTS[model]

    def call(job):
        try:
            resp = modelapi.chat(
                ep, [{"role": "user", "content": job["prompt"]}],
                max_tokens=job["max_tokens"], temperature=job.get("temperature"),
                top_p=job.get("top_p"), reasoning_effort=job.get("reasoning_effort"),
                affinity_key=f"{job['item_id']}:{job['prompt_version']}",
            )
        except Exception as e:
            return {**job, "prompt": None, "error": f"{type(e).__name__}: {e}"}
        choice = resp["choices"][0]
        msg = choice["message"]
        usage = resp.get("usage") or {}
        return {
            **job, "prompt": None,  # prompts are reproducible from the item
            "text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "gen_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "served_model": resp.get("model"), "endpoint_url": ep["url"],
            "request_id": resp.get("id"),
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(call, jobs))


# ---------------------------------------------------------------- sandbox stages


@app.function(image=image, timeout=900)
def score_in_sandbox(items_jsonl, responses_jsonl):
    """Parse and score every response inside a throwaway Sandbox."""
    import config
    import parse
    import score_sandbox
    import verify

    sb = modal.Sandbox.create("sleep", "infinity", app=app, image=sandbox_image)
    try:
        _seed_lab(sb, [config, parse, verify, score_sandbox])
        sb.filesystem.write_text(items_jsonl, "/work/items.jsonl")
        sb.filesystem.write_text(responses_jsonl, "/work/responses.jsonl")
        p = sb.exec("python", "/lab/score_sandbox.py",
                    "/work/items.jsonl", "/work/responses.jsonl", "/work/scores.jsonl")
        p.wait()
        if p.returncode != 0:
            raise RuntimeError("sandbox scoring failed: " + p.stderr.read())
        return sb.filesystem.read_text("/work/scores.jsonl")
    finally:
        sb.terminate()


@app.function(image=image, timeout=900)
def generate_in_sandbox(code, sizes, per_size, seed_base):
    """Run agent-written generator code inside a Sandbox and return candidate puzzles.

    Contract: the code defines `draw(size: int, rng: random.Random) -> (numbers, target)`.
    Candidates are solvability-checked inside the sandbox; failures are reported, not fatal.
    """
    import json

    import config
    import gen_driver
    import solve
    import verify

    sb = modal.Sandbox.create("sleep", "infinity", app=app, image=sandbox_image)
    try:
        _seed_lab(sb, [config, verify, solve, gen_driver])
        sb.filesystem.write_text(code, "/work/gen.py")
        spec = json.dumps({"sizes": sizes, "per_size": per_size, "seed_base": seed_base})
        sb.filesystem.write_text(spec, "/work/spec.json")
        p = sb.exec("python", "/lab/gen_driver.py", "/work/spec.json", "/work/gen.py",
                    "/work/candidates.jsonl")
        p.wait()
        out = p.stdout.read()
        err = p.stderr.read()
        candidates = []
        try:
            raw = sb.filesystem.read_text("/work/candidates.jsonl")
            candidates = [json.loads(l) for l in raw.splitlines() if l.strip()]
        except Exception:
            pass
        return {"candidates": candidates, "stdout": out, "stderr": err,
                "returncode": p.returncode}
    finally:
        sb.terminate()


@app.function(image=image, timeout=900)
def synlogic_in_sandbox(cells, per_cell, seed_base):
    """Clone SynLogic inside a Sandbox and generate Futoshiki candidates for the given cells.

    cells: [{"size": int, "level": int}]. Returns {"candidates": [...], "returncode", ...};
    failures are reported, not fatal — the run continues with the other generators.
    """
    import json

    import config
    import gen_futoshiki
    import items as items_mod
    import synlogic_driver

    sb = modal.Sandbox.create("sleep", "infinity", app=app, image=synlogic_sandbox_image)
    try:
        _seed_lab(sb, [config, gen_futoshiki, items_mod, synlogic_driver])
        spec = json.dumps({"repo": config.SYNLOGIC_REPO, "commit": config.SYNLOGIC_COMMIT,
                           "cells": cells, "per_cell": per_cell, "seed_base": seed_base})
        sb.filesystem.write_text(spec, "/work/spec.json")
        p = sb.exec("python", "/lab/synlogic_driver.py", "/work/spec.json", "/work/candidates.jsonl")
        p.wait()
        out = p.stdout.read()
        err = p.stderr.read()
        candidates = []
        try:
            raw = sb.filesystem.read_text("/work/candidates.jsonl")
            candidates = [json.loads(l) for l in raw.splitlines() if l.strip()]
        except Exception:
            pass
        return {"candidates": candidates, "stdout": out[-1000:], "stderr": err[-1000:],
                "returncode": p.returncode}
    finally:
        sb.terminate()


# ---------------------------------------------------------------- orchestrator


def _status(run_dir, volume, **kw):
    import json
    from pathlib import Path

    path = Path(run_dir) / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {"run_id": Path(run_dir).name}
    status.update(kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, default=str, indent=2))
    volume.commit()


@app.function(image=image, secrets=[proxy_secret], volumes={RUNS: runs_volume}, timeout=3600)
def run_experiment(run_id, claim, spec_override=None):
    import json
    from pathlib import Path

    run_dir = Path(RUNS) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    events = []

    def log(stage, **kw):
        import datetime
        events.append({"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "stage": stage, **kw})
        _status(run_dir, runs_volume, stage=stage, events=events, claim=claim, **kw)

    try:
        log("planning")
        spec = _plan(claim, spec_override)
        (run_dir / "spec.json").write_text(json.dumps(spec, indent=2, default=str))
        log("planned", spec=spec)

        log("generating")
        its, gen_meta = _generate_items(spec)
        import items as items_mod
        items_mod.write_jsonl(run_dir / "items.jsonl", its)
        log("generated", n_items=len(its), generation=gen_meta)

        log("evaluating")
        jobs = _expand_jobs(its, spec)
        by_model = {m: [j for j in jobs if j["model"] == m] for m in spec["models"]}
        responses, resp_meta = [], {}
        for batch in evaluate_model_jobs.starmap(
                [(m, js) for m, js in by_model.items()], return_exceptions=True):
            if isinstance(batch, Exception):
                resp_meta.setdefault("errors", []).append(str(batch))
            else:
                responses += [r for r in batch if "error" not in r]
                resp_meta.setdefault("errors", []).extend(
                    r["error"] for r in batch if "error" in r)
        items_mod.write_jsonl(run_dir / "responses.jsonl", responses)
        log("evaluated", n_responses=len(responses), **resp_meta)

        log("verifying")
        items_jsonl = "\n".join(json.dumps({k: it[k] for k in
                        ("id", "task", "generator", "region", "params", "puzzle")}) for it in its)
        resp_jsonl = "\n".join(json.dumps(r) for r in responses)
        scores_jsonl = score_in_sandbox.remote(items_jsonl, resp_jsonl)
        (run_dir / "scores.jsonl").write_text(scores_jsonl)
        scored = [json.loads(l) for l in scores_jsonl.splitlines() if l.strip()]
        log("verified", n_scored=len(scored))

        log("analyzing")
        import analysis
        out = analysis.run(scored)
        stats = {"tables": out["tables"], "n_scored": out["n_scored"],
                 # the critic needs to see truncation/parse failure rates to audit validity
                 "parse_status": out["parse_status"].round(3).to_dict("records"),
                 "results_summary": _summarize_results(out["results"])}
        (run_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
        plots = _plots(out["cells"], run_dir)
        log("analyzed", results=stats["results_summary"])

        log("reporting")
        report, audit = _report(claim, spec, stats, gen_meta, run_dir)
        (run_dir / "report.md").write_text(report, encoding="utf-8")
        (run_dir / "audit.md").write_text(audit, encoding="utf-8")
        log("done", report="report.md", files=sorted(p.name for p in run_dir.iterdir()))
        return {"run_id": run_id, "stats": stats["results_summary"]}
    except Exception as e:
        log("error", error=f"{type(e).__name__}: {e}")
        raise


def _summarize_results(results):
    """Compact per-(task,prompt_version) digest for status + the report prompt."""
    out = {}
    for key, res in results.items():
        out[key] = {
            "sets": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                     for r in res["sets"]],
            "generator_gap": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                              for r in res["gap"]],
            "did": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                    for r in res["did"]],
            "ranking_flips": [r for r in res["flips"] if r["swapped"]],
            "n_flip_pairs": len(res["flips"]),
        }
    return out


# ---------------------------------------------------------------- stages


def _plan(claim, override):
    """LLM turns the claim into an experiment spec; falls back to DEFAULT_SPEC."""
    import json
    import modelapi
    import config

    spec = dict(config.DEFAULT_SPEC)
    planned = {}
    task_choices = json.dumps(
        {t: {"sizes": s["sizes"], "levels": s["levels"], "generators": s["generators"]}
         for t, s in config.TASKS.items()})
    try:
        ep = config.MODEL_ENDPOINTS[config.AGENT_MODEL]
        prompt = (
            "You are planning a benchmark-contamination experiment. Given a research claim, pick "
            "the task it is about and output a JSON object with keys: task (one of "
            f"{list(config.TASKS)}; countdown = arithmetic puzzles combining a list of numbers "
            "into a target, training range 3-4 numbers; futoshiki = Latin-square inequality "
            "puzzles, training range 4x4), sizes, levels, generators, prompt_versions (subset of "
            "[\"native\",\"canonical\"]), items_per_cell (int 4-20), samples (int 1-4), max_tokens "
            "(int), reasoning_effort (one of none/low/high), hypothesis (one sentence). Allowed "
            "values per task: " + task_choices + ". For task=countdown you may also emit "
            "generator_code (Python source defining draw(size, rng) -> (numbers:list[int], "
            "target:int), a novel Countdown-style generator to add as an extra away distribution). "
            "Futoshiki reasoning traces run long; prefer reasoning_effort=low or max_tokens>=8192 "
            "for it. Claim: " + claim + "\nReturn only JSON."
        )
        resp = modelapi.chat(ep, [{"role": "user", "content": prompt}],
                             max_tokens=4096, reasoning_effort="low",
                             affinity_key="planner")
        text = resp["choices"][0]["message"]["content"]
        body = text[text.index("{"):text.rindex("}") + 1]
        planned = json.loads(body)
        for k in ("task", "sizes", "levels", "generators", "prompt_versions", "items_per_cell",
                  "samples", "max_tokens", "reasoning_effort", "generator_code"):
            if k in planned and planned[k] is not None:
                spec[k] = planned[k]
        spec["hypothesis"] = planned.get("hypothesis", claim)
    except Exception as e:
        spec["planner_error"] = f"{type(e).__name__}: {e}"
        spec["hypothesis"] = claim

    # Explicit caller overrides beat both defaults and the plan.
    if override:
        spec.update({k: v for k, v in override.items() if v is not None})
    chosen = set(planned) | set(override or {})

    # Clamp every field to the task's legal values. A field the planner/caller never picked
    # (e.g. countdown's defaults carried into a futoshiki run) resets to the task defaults.
    if spec.get("task") not in config.TASKS:
        spec["task"] = config.DEFAULT_SPEC["task"]
    tspec = config.TASKS[spec["task"]]
    for k, legal in (("sizes", tspec["sizes"]), ("levels", tspec["levels"]),
                     ("generators", tspec["generators"])):
        vals = [v for v in spec.get(k, []) if v in legal]
        if not vals or (spec["task"] != config.DEFAULT_SPEC["task"] and k not in chosen):
            vals = list(legal)
        spec[k] = vals
    spec["prompt_versions"] = [p for p in spec.get("prompt_versions", ["native"])
                               if p in ("native", "canonical")] or ["native", "canonical"]
    if spec["task"] != "countdown":
        spec.pop("generator_code", None)

    lim = config.SPEC_LIMITS
    spec["items_per_cell"] = max(2, min(int(spec["items_per_cell"]), lim["items_per_cell"]))
    spec["samples"] = max(1, min(int(spec["samples"]), lim["samples"]))
    spec["max_tokens"] = max(4096, int(spec["max_tokens"]))  # reasoning models need headroom
    spec["models"] = [m for m in spec.get("models", config.DEFAULT_SPEC["models"])
                      if m in config.MODEL_ENDPOINTS][:lim["models"]]
    cells = len(spec["sizes"]) * len(spec["levels"]) * len(spec["generators"])
    while cells > lim["cells"]:
        spec["sizes"] = spec["sizes"][:-1]
        cells = len(spec["sizes"]) * len(spec["levels"]) * len(spec["generators"])
    return spec


def _accept(task, gen, raw, size, level, seed, train_hashes, seen, meta):
    """One candidate item through the contamination and solvability gates (mirrors the harness's
    make_one). Returns a built item or None; rejection reasons are counted in meta."""
    import config
    import items as items_mod
    import prompts
    import solve

    puzzle = raw["puzzle"]
    if items_mod.canonical_hash(task, puzzle) in train_hashes:
        meta["dropped_in_training_set"] += 1
        return None
    answer, n_solutions, solution = raw["answer"], None, None
    if task == "futoshiki":
        n_solutions, solution = solve.solve_futoshiki(puzzle, limit=2)
        if n_solutions == 0:
            meta["unsolvable"] += 1
            return None
        if config.FUTOSHIKI_REQUIRE_UNIQUE and n_solutions > 1:
            meta["not_unique"] = meta.get("not_unique", 0) + 1
            return None
    it = items_mod.make_item(
        task=task, generator=gen, commit=raw["commit"], size=size, level=level,
        native_params=raw["native_params"], seed=seed, purpose="eval", puzzle=puzzle,
        answer=answer, answer_source="generator", native_text=raw["native_text"],
        native=raw["native"], n_solutions=n_solutions)
    if it["id"] in seen:
        return None
    if answer is None or not solve.reference_passes(it):
        it["reference_note"] = "reference_missing" if answer is None else "reference_failed"
        if task == "futoshiki":
            it["answer"] = solution
        else:
            it["answer"] = solve.solve_countdown(puzzle["numbers"], puzzle["target"])
            if it["answer"] is None:
                meta["unsolvable"] += 1
                return None
        it["answer_source"] = "solver"
        if not solve.reference_passes(it):
            meta["unsolvable"] += 1
            return None   # a solver answer failing our own checker means a bug upstream
    seen.add(it["id"])
    return prompts.build_prompts(it)


def _draw_cell(task, gen, size, level, spec, train_hashes, seen, meta):
    """In-process draws for one cell until items_per_cell pass the gates."""
    if task == "countdown":
        import gen_countdown as adapter
    else:
        import gen_futoshiki as adapter
    out, seed = [], spec["seed_base"]
    attempts = 0
    while len(out) < spec["items_per_cell"] and attempts < spec["items_per_cell"] * 20:
        seed += 1
        attempts += 1
        try:
            raw = adapter.generate(gen, size, level, seed)
        except Exception:
            meta["generator_errors"] = meta.get("generator_errors", 0) + 1
            continue
        it = _accept(task, gen, raw, size, level, seed, train_hashes, seen, meta)
        if it is not None:
            out.append(it)
    return out


def _generate_items(spec):
    """Build eval items for every cell x generator; drop anything matching the training set."""
    import config
    import items as items_mod
    import training_sets

    task = spec["task"]
    train_hashes = training_sets.training_hashes(task, RUNS + "/cache")
    runs_volume.commit()

    made_items, meta = [], {"dropped_in_training_set": 0, "unsolvable": 0, "agent_generator": None}
    seen = set()
    synlogic_cells = []
    for size in spec["sizes"]:
        for level in spec["levels"]:
            for gen in spec["generators"]:
                if gen == "synlogic":   # not pip-installable: cloned inside a Sandbox
                    synlogic_cells.append({"size": size, "level": level})
                    continue
                made_items += _draw_cell(task, gen, size, level, spec, train_hashes, seen, meta)

    if synlogic_cells:
        meta["synlogic_sandbox"] = _synlogic_items(spec, synlogic_cells, train_hashes,
                                                   seen, meta, made_items)
    if spec.get("generator_code") and task == "countdown":
        meta["agent_generator"] = _agent_items(spec, train_hashes, made_items, seen)
    return made_items, meta


def _synlogic_items(spec, cells, train_hashes, seen, meta, made_items):
    """Sandbox-run the SynLogic Futoshiki generator; admit passing puzzles under 'synlogic'."""
    res = synlogic_in_sandbox.remote(cells, spec["items_per_cell"], spec["seed_base"] + 555_000)
    smeta = {"returncode": res["returncode"], "stderr": res["stderr"][-500:],
             "stdout": res["stdout"][-500:], "candidates": len(res["candidates"])}
    for cand in res["candidates"]:
        it = _accept("futoshiki", "synlogic", cand, cand["size"], cand["level"], cand["seed"],
                     train_hashes, seen, meta)
        if it is not None:
            made_items.append(it)
    return smeta


def _agent_items(spec, train_hashes, made_items, seen):
    """Sandbox-run the planner's generator_code; add passing puzzles as generator 'agent'."""
    import config
    import items as items_mod
    import prompts

    res = generate_in_sandbox.remote(spec["generator_code"], spec["sizes"],
                                   spec["items_per_cell"], spec["seed_base"] + 777_000)
    meta = {"returncode": res["returncode"], "stderr": res["stderr"][-500:],
            "candidates": len(res["candidates"])}
    for cand in res["candidates"]:
        puzzle = items_mod.canonical_countdown(cand["numbers"], cand["target"])
        if items_mod.canonical_hash("countdown", puzzle) in train_hashes:
            meta["dropped_in_training_set"] = meta.get("dropped_in_training_set", 0) + 1
            continue
        numbers = ", ".join(map(str, cand["numbers"]))
        it = items_mod.make_item(
            task="countdown", generator="agent", commit="agent-proposed", size=cand["size"],
            level=0, native_params={"size": cand["size"]}, seed=cand["seed"], purpose="eval",
            puzzle=puzzle, answer=cand["answer"], answer_source="solver",
            native_text=(f"Using the numbers {numbers}, create an equation that equals "
                         f"{cand['target']}. You can use basic arithmetic operations "
                         f"(+, -, *, /) and each number can only be used once."),
            native={"source": "agent", "seed": cand["seed"]})
        if it["id"] in seen:
            continue
        seen.add(it["id"])
        made_items.append(prompts.build_prompts(it))
    return meta


def _expand_jobs(its, spec):
    import config

    jobs = []
    for it in its:
        for m in spec["models"]:
            for pv in spec["prompt_versions"]:
                prompt = it[f"prompt_{pv}"]
                for s in range(spec["samples"]):
                    jobs.append({
                        "item_id": it["id"], "generator": it["generator"], "region": it["region"],
                        "task": it["task"], "model": m, "prompt_version": pv, "sample": s,
                        "prompt": prompt, "wrapper_version": it.get("wrapper_version"),
                        "max_tokens": spec["max_tokens"],
                        "reasoning_effort": spec.get("reasoning_effort"),
                        "temperature": config.SAMPLING["temperature"],
                        "top_p": config.SAMPLING["top_p"],
                    })
    return jobs


def _plots(cells, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import config

    paths = []
    for (task, version), sub in cells.groupby(["task", "prompt_version"]):
        spec = config.TASKS[task]
        in_sizes = sorted({s for s, _ in spec["range_b"]})
        by_size = sub.groupby(["model", "home_away", "size"])["acc"].mean().reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, side in zip(axes, ["home", "away"]):
            part = by_size[by_size["home_away"] == side]
            for model, g in part.groupby("model"):
                ax.plot(g["size"], g["acc"], marker="o", label=model)
            if in_sizes:
                ax.axvspan(min(in_sizes) - 0.5, max(in_sizes) + 0.5, color="grey", alpha=0.15,
                           label="training range B")
            ax.set_title(f"{side}: {spec['home'] if side == 'home' else 'away generators'}")
            ax.set_xlabel(spec["size_label"])
            ax.set_xticks(spec["sizes"])
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("accuracy")
        axes[1].legend(fontsize=8, loc="upper right")
        fig.suptitle(f"{task} - {version} prompt")
        fig.tight_layout()
        path = run_dir / f"plot_{task}_{version}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def _report(claim, spec, stats, gen_meta, run_dir):
    """Two agent passes: report writer, then methods critic."""
    import json

    import modelapi
    import config

    ep = config.MODEL_ENDPOINTS[config.AGENT_MODEL]
    ctx = json.dumps({"claim": claim, "spec": {k: v for k, v in spec.items()
                      if k != "generator_code"}, "stats": stats["results_summary"],
                      "parse_status": stats["parse_status"],
                      "generation": gen_meta}, indent=2, default=str)
    report_prompt = (
        "You wrote and ran a benchmark-contamination experiment. Write a concise markdown report "
        "with sections: Hypothesis, Design (cells, generators, prompts, contamination controls), "
        "Results (accuracy per item set with 95% CIs, generator gap, ranking flips; note there is "
        "no model trained on the home distribution in this panel unless the stats show an 'exposed' "
        "role), and Interpretation. Numbers must come only from the JSON below; do not invent "
        "values.\n\n" + ctx)
    audit_prompt = (
        "You are a methods critic reviewing an automated benchmark-contamination experiment. "
        "Given the design and statistics below, write a short 'Methods audit' section listing the "
        "three biggest threats to validity (e.g. no exposed model in the panel, power, generator "
        "confounds, parse/truncation issues, agent-proposed generator quality) and what would "
        "falsify the conclusion.\n\n" + ctx)
    def ask(prompt, tokens):
        for _ in range(3):
            text = modelapi.chat(ep, [{"role": "user", "content": prompt}],
                                 max_tokens=tokens, reasoning_effort="low")["choices"][0]["message"]["content"]
            if text and len(text.strip()) > 20:
                return text
        return text or "_No response from the agent model._"

    report = ask(report_prompt, 4096)
    audit = ask(audit_prompt, 2048)
    return report, audit


# ---------------------------------------------------------------- web endpoint


INDEX_HTML = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Automated Contamination Lab</title>
<style>
:root{--bg:#0b0d0c;--card:#121614;--line:#1f2521;--txt:#e9ece8;--mut:#8a948d;
  --acc:#7fee64;--acc-dim:#3a5a33;--err:#ff6b6b}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:15px/1.55 -apple-system,'Segoe UI',Inter,Roboto,sans-serif;
  margin:0;padding:28px 16px 64px}
.wrap{max-width:920px;margin:0 auto}
.hero{margin-bottom:26px}
.hero h1{font-size:26px;font-weight:700;margin:0 0 8px;letter-spacing:-.01em}
.hero p{color:var(--mut);font-size:15px;max-width:640px;margin:0}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--acc);margin-right:8px}
.steps{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:18px 0 22px}
.step{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 10px;
  text-align:center;position:relative;transition:border-color .3s}
.step .n{width:26px;height:26px;border-radius:50%;border:1px solid var(--line);color:var(--mut);
  display:inline-flex;align-items:center;justify-content:center;font-size:12.5px;font-weight:700;margin-bottom:7px}
.step .t{font-size:12px;font-weight:600;margin-bottom:3px}
.step .d{font-size:10.5px;color:var(--mut);line-height:1.35}
.step.done{border-color:var(--acc-dim)}
.step.done .n{background:var(--acc);border-color:var(--acc);color:#0b0d0c}
.step.live{border-color:var(--acc)}
.step.live .n{border-color:var(--acc);color:var(--acc)}
.step.err{border-color:var(--err)}.step.err .n{border-color:var(--err);color:var(--err)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin-bottom:14px}
textarea{width:100%;height:80px;background:var(--bg);border:1px solid var(--line);border-radius:10px;
  color:var(--txt);padding:12px;font:inherit;resize:vertical}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
select{background:var(--bg);border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:7px 10px;font:inherit}
label.chk{color:var(--mut);font-size:13px;display:flex;gap:6px;align-items:center}
button{background:var(--acc);color:#0b0d0c;border:0;border-radius:999px;padding:10px 22px;
  font:600 14px inherit;cursor:pointer;margin-left:auto}
button:hover{filter:brightness(1.08)}
#st{color:var(--mut);font-size:13.5px;margin-top:10px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:10px;margin-top:14px}
.stat{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.stat span{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.08em}
.bars{margin-top:6px}
.bar-row{display:grid;grid-template-columns:150px 1fr 52px;gap:10px;align-items:center;
  padding:5px 0;font-size:12.5px}
.bar-row .m{color:var(--mut);font-family:ui-monospace,monospace;font-size:11.5px;overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap}
.track{height:14px;background:var(--bg);border:1px solid var(--line);border-radius:7px;overflow:hidden}
.fill{height:100%;background:var(--acc);border-radius:6px 0 0 6px;transition:width .8s ease}
.fill.exp{background:#58c7ff}
.bar-v{text-align:right;font-variant-numeric:tabular-nums;font-size:12px}
.vs{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.vs h4{margin:2px 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--mut)}
.vs h4 b{color:var(--txt)}
h2{font-size:13px;letter-spacing:.1em;text-transform:uppercase;color:var(--mut);margin:26px 0 10px;font-weight:600}
details.card{padding:0}
details.card summary{padding:16px 18px;cursor:pointer;font-weight:600;font-size:14px;list-style:none}
details.card summary:before{content:'+ ';color:var(--acc)}
details.card[open] summary:before{content:'– '}
details.card .body{padding:0 18px 16px}
.md h1{font-size:19px}.md h2{font-size:16px;margin:18px 0 8px;text-transform:none;letter-spacing:0;color:var(--txt)}
.md h3{font-size:14px;margin:14px 0 6px}
.md p{margin:8px 0}.md ul{margin:6px 0;padding-left:20px}.md li{margin:3px 0}
.md code{background:var(--bg);border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:12.5px}
.md table{border-collapse:collapse;margin:10px 0;font-size:13px;font-variant-numeric:tabular-nums}
.md td{border:1px solid var(--line);padding:5px 10px}
.md tr:first-child td{color:var(--acc);font-weight:600}
img{max-width:100%;border-radius:10px;margin:8px 0}
.run{display:flex;gap:10px;align-items:baseline;padding:9px 2px;border-bottom:1px solid var(--line);cursor:pointer}
.run:hover{background:#151a17}
.run .id{font-family:ui-monospace,monospace;font-size:12.5px}
.pill{border-radius:999px;padding:1px 9px;font-size:11px;border:1px solid var(--line);color:var(--mut)}
.pill.done{border-color:var(--acc);color:var(--acc)}
.pill.error{border-color:var(--err);color:var(--err)}
.run .c{color:var(--mut);font-size:12.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
@media(max-width:760px){.steps{grid-template-columns:repeat(3,1fr)}.vs{grid-template-columns:1fr}}
</style>
<div class="wrap">
<div class="hero">
<h1><span class="dot"></span>Automated Contamination Lab</h1>
<p>Type a claim about whether a model's benchmark score is real. An agent plans the experiment,
generates fresh test puzzles (deduplicated against the actual training data), runs a panel of
models in parallel, checks every answer, and hands you a report — with statistics, not vibes.</p>
</div>

<div class="steps" id="steps"></div>

<div class="card">
<textarea id="c" placeholder="Your claim…">Models that trained on Countdown-style puzzles show inflated puzzle-benchmark scores.</textarea>
<div class="row">
<select id="t"><option value="">planner picks the task</option>
<option value="countdown">countdown (arithmetic)</option><option value="futoshiki">futoshiki (grid puzzle)</option></select>
<label class="chk"><input type="checkbox" id="x"> include models that trained on the task (GPU)</label>
<button onclick="go()">Run experiment</button>
</div><div id="st"></div></div>

<div id="glance"></div>

<details class="card" id="repwrap" style="display:none">
<summary>Full report + methods audit</summary>
<div class="body"><div class="md" id="rep"></div><h2>Methods audit</h2><div class="md" id="aud"></div>
<h2>Plots</h2><div id="plots"></div></div>
</details>

<h2>Recent runs</h2><div class="card" id="runs"></div>
</div>
<script>
const STAGES=[
 ['Plan','An LLM designs the experiment: which task, sizes, generators, budget'],
 ['Generate','Fresh puzzles are drawn from each generator; anything matching the real training set is dropped'],
 ['Evaluate','Every model answers every puzzle — hundreds of parallel calls through Modal'],
 ['Verify','Each answer is parsed and checked inside a disposable sandbox'],
 ['Analyze','Bootstrap statistics: accuracy per item set, generator gap, ranking flips'],
 ['Report','A second agent writes the report — and a critic audits the methods']];
const MAP={planning:0,planned:0,generating:1,generated:1,evaluating:2,evaluated:2,
  verifying:3,verified:3,analyzing:4,analyzed:4,reporting:5,done:6,error:-1};
const EXPLAIN={planning:'The agent is designing the experiment…',
 generating:'Drawing puzzles and filtering out anything from the training set…',
 evaluating:'Models are answering — hundreds of parallel calls…',
 verifying:'Parsing and checking answers in a sandbox…',
 analyzing:'Bootstrapping the statistics…',
 reporting:'Writing the report and the methods audit…'};
let timer=null;
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function md(t){
  const lines=esc(t).split('\\n');let out='',inL=false,inT=false;
  const inline=s=>s.replace(/\\*\\*(.+?)\\*\\*/g,'<b>$1</b>')
    .replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\\*(.+?)\\*/g,'<i>$1</i>');
  for(const ln of lines){
    if(/^\\s*\\|.*\\|\\s*$/.test(ln)){
      if(/^\\s*\\|[\\s:\\-|]+\\|\\s*$/.test(ln))continue;
      if(!inT){out+='<table>';inT=true;}
      out+='<tr>'+ln.trim().replace(/^\\||\\|$/g,'').split('|')
        .map(c=>'<td>'+inline(c.trim())+'</td>').join('')+'</tr>';continue;}
    if(inT){out+='</table>';inT=false;}
    let m;
    if(m=ln.match(/^#\\s+(.*)/)){out+='<h2>'+inline(m[1])+'</h2>';continue;}
    if(m=ln.match(/^#{2,3}\\s+(.*)/)){out+='<h3>'+inline(m[1])+'</h3>';continue;}
    if(m=ln.match(/^\\s*[-*]\\s+(.*)/)){if(!inL){out+='<ul>';inL=true;}
      out+='<li>'+inline(m[1])+'</li>';continue;}
    if(m=ln.match(/^\\s*\\d+\\.\\s+(.*)/)){if(!inL){out+='<ul>';inL=true;}
      out+='<li>'+inline(m[1])+'</li>';continue;}
    if(inL){out+='</ul>';inL=false;}
    if(ln.trim()==='')continue;
    out+='<p>'+inline(ln)+'</p>';}
  if(inT)out+='</table>';if(inL)out+='</ul>';return out;}
function stepsHtml(s){
  let cur=s?s.stage:null,i=cur!=null&&MAP[cur]!==undefined?MAP[cur]:-1,err=cur==='error';
  if(err){
    const evs=(s.events||[]).filter(e=>e.stage!=='error');
    const last=evs.length?evs[evs.length-1].stage:'planning';
    i=MAP[last]!==undefined?MAP[last]:0;}
  return STAGES.map((st,j)=>{
    let cls='step';
    if(err){if(j<i)cls+=' done';else if(j===i)cls+=' err';}
    else if(i>-1&&(j<i||cur==='done'))cls+=' done';
    else if(j===i)cls+=' live';
    return '<div class="'+cls+'"><div class="n">'+(j+1)+'</div><div class="t">'+st[0]+
      '</div><div class="d">'+st[1]+'</div></div>';}).join('');}
function bars(rows){
  const mx=1;
  return rows.map(r=>'<div class="bar-row"><span class="m">'+r.model+
    (r.role==='exposed'?' ●':'' )+'</span><div class="track"><div class="fill'+
    (r.role==='exposed'?' exp':'')+'" style="width:'+Math.round(r.acc*100)+'%"></div></div>'+
    '<span class="bar-v">'+Math.round(r.acc*100)+'%</span></div>').join('');}
function glanceHtml(s){
  const res=s.results||{};let html='';
  for(const key of Object.keys(res)){
    const r=res[key],sets=r.sets||[];
    const g1=sets.filter(x=>x.set==='G1'),gold=sets.filter(x=>x.set==='gold');
    if(!g1.length||!gold.length)continue;
    const flips=(r.ranking_flips||[]).length;
    const did=(r.did||[]).map(d=>'<div class="stat"><b>'+d.verdict.slice(0,18)+'</b><span>DiD: '+
      esc(d.exposed)+' vs '+esc(d.versus)+'</span></div>').join('');
    html+='<h2>Results at a glance · '+esc(key)+'</h2><div class="card"><div class="vs">'+
      '<div><h4>what a static benchmark sees (G1)</h4>'+bars(g1)+'</div>'+
      '<div><h4>held-out items (gold)</h4>'+bars(gold)+'</div></div>'+
      '<div class="stats"><div class="stat"><b>'+flips+'</b><span>ranking flips</span></div>'+did+
      '</div></div>';}
  return html;}
async function loadRuns(){
  const rs=await (await fetch('/runs')).json();
  document.getElementById('runs').innerHTML=rs.map(r=>
    '<div class="run" onclick="watch(\\''+r.run_id+'\\')"><span class="id">'+r.run_id+
    '</span><span class="pill">'+(r.task||'—')+'</span>'+
    '<span class="pill '+r.stage+'">'+r.stage+'</span><span class="c">'+esc(r.claim)+
    '</span></div>').join('')||'<span style="color:var(--mut)">no runs yet</span>';}
async function go(){
  clearInterval(timer);document.getElementById('glance').innerHTML='';
  document.getElementById('repwrap').style.display='none';
  document.getElementById('st').textContent='starting…';
  const body={claim:document.getElementById('c').value};
  const t=document.getElementById('t').value;
  if(t||document.getElementById('x').checked){
    body.spec={};if(t)body.spec.task=t;
    if(document.getElementById('x').checked)
      body.spec.models=['deepseek-v41-flash','glm-53-flash','inkling-2-small',
                        'countdown-rl-3b','synlogic-7b'];}
  const r=await fetch('/runs',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body)});
  const {run_id}=await r.json();watch(run_id);}
function watch(id){clearInterval(timer);poll(id);timer=setInterval(()=>poll(id),5000);}
async function poll(id){
  const s=await (await fetch('/runs/'+id)).json();
  if(s.error&&!s.stage){return;}
  document.getElementById('steps').innerHTML=stepsHtml(s);
  document.getElementById('st').textContent=
    (EXPLAIN[s.stage]||('run '+id+' · '+s.stage))+(s.error?' — '+s.error:'');
  if(s.stage==='done'||s.stage==='error'){clearInterval(timer);loadRuns();
    if(s.stage==='done'){
      document.getElementById('glance').innerHTML=glanceHtml(s);
      const rep=await (await fetch('/runs/'+id+'/files/report.md')).text();
      const aud=await (await fetch('/runs/'+id+'/files/audit.md')).text();
      document.getElementById('rep').innerHTML=md(rep);
      document.getElementById('aud').innerHTML=md(aud);
      document.getElementById('plots').innerHTML=
        (s.files||[]).filter(f=>f.startsWith('plot_')).map(f=>
          '<img src="/runs/'+id+'/files/'+f+'">').join('');
      document.getElementById('repwrap').style.display='block';}}}
document.getElementById('steps').innerHTML=stepsHtml(null);
loadRuns();
</script>"""


@app.function(image=image, volumes={RUNS: runs_volume}, secrets=[proxy_secret])
@modal.asgi_app()
def web():
    import json
    import uuid
    from pathlib import Path

    from fastapi import FastAPI
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    api = FastAPI()

    @api.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    @api.post("/runs")
    def start(payload: dict):
        run_id = uuid.uuid4().hex[:12]
        claim = (payload or {}).get("claim") or "Is benchmark accuracy on Countdown inflated?"
        run_experiment.spawn(run_id, claim, (payload or {}).get("spec"))
        return {"run_id": run_id}

    @api.get("/runs")
    def list_runs():
        runs_volume.reload()
        base = Path(RUNS)
        out = []
        for d in sorted((p for p in base.iterdir() if p.is_dir() and p.name != "cache"),
                        key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            st = d / "status.json"
            if st.exists():
                s = json.loads(st.read_text())
                out.append({"run_id": d.name, "stage": s.get("stage"),
                            "claim": (s.get("claim") or "")[:80],
                            "task": (s.get("spec") or {}).get("task")})
        return out

    @api.get("/runs/{run_id}")
    def status(run_id: str):
        runs_volume.reload()
        p = Path(RUNS) / run_id / "status.json"
        if not p.exists():
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return json.loads(p.read_text())

    @api.get("/runs/{run_id}/files/{name}")
    def file(run_id: str, name: str):
        runs_volume.reload()
        p = Path(RUNS) / run_id / name
        if not p.exists() or p.is_dir():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p)

    return api


# ---------------------------------------------------------------- local entrypoint


@app.local_entrypoint()
def main(claim: str = "Models that trained on Countdown-style puzzles show inflated "
                      "puzzle-benchmark scores",
         items: int = 8, samples: int = 1):
    import uuid

    run_id = uuid.uuid4().hex[:12]
    print(f"run {run_id}: {claim}")
    print(run_experiment.remote(run_id, claim,
                                {"items_per_cell": items, "samples": samples}))
    print(f"artifacts on the research-runs volume under /runs/{run_id}")
