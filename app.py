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


INDEX_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Contamination Lab</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0a0a0a;--side:#0d0d0d;--panel:#111111;--panel2:#161616;--hover:#1a1a1a;
  --line:#1f1f1f;--line2:#2a2a2a;--txt:#ededed;--mut:#9a9a9a;--dim:#636363;
  --g:#7fee64;--g-soft:rgba(127,238,100,.10);--g-line:rgba(127,238,100,.35);
  --red:#ff6161;--red-soft:rgba(255,97,97,.10);--blue:#6cb6ff;--amber:#f5c451;
  --mono:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--txt);font:14px/1.5 Inter,-apple-system,'Segoe UI',Roboto,sans-serif;
  -webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
.mono{font-family:var(--mono)}
.mut{color:var(--mut)}.dim{color:var(--dim)}

/* top bar */
.top{height:52px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:18px;padding:0 18px;
  position:sticky;top:0;background:rgba(10,10,10,.85);backdrop-filter:blur(8px);z-index:5}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;letter-spacing:-.01em}
.mark{width:20px;height:20px;border-radius:5px;background:linear-gradient(135deg,#a6f58f,#4fc43a);
  display:grid;place-items:center}
.mark i{width:7px;height:7px;border-radius:2px;background:#0a0a0a}
.crumbs{display:flex;align-items:center;gap:8px;color:var(--mut);font-size:13px}
.crumbs .sep{color:var(--dim)}
.crumbs .cur{color:var(--txt)}
.top-r{margin-left:auto;display:flex;align-items:center;gap:12px}
.chip{font:500 11.5px var(--mono);color:var(--mut);border:1px solid var(--line2);border-radius:6px;padding:3px 8px}
.chip.g{color:var(--g);border-color:var(--g-line);background:var(--g-soft)}

/* buttons */
.btn{display:inline-flex;align-items:center;gap:8px;background:var(--g);color:#0a0a0a;border:0;border-radius:7px;
  padding:8px 14px;font:600 13px Inter,sans-serif;cursor:pointer;transition:filter .15s}
.btn:hover{filter:brightness(1.1)}
.btn:disabled{opacity:.5;cursor:default}
.btn.ghost{background:transparent;color:var(--txt);border:1px solid var(--line2)}
.btn.ghost:hover{background:var(--hover);filter:none}

/* layout */
.layout{display:grid;grid-template-columns:280px 1fr;min-height:calc(100vh - 52px)}
.side{border-right:1px solid var(--line);background:var(--side);padding:14px 10px;overflow:auto;
  position:sticky;top:52px;height:calc(100vh - 52px)}
.side-h{display:flex;justify-content:space-between;align-items:center;padding:4px 8px 10px;
  font-size:11.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);font-weight:600}
.rl{display:block;padding:9px 10px;border-radius:7px;margin-bottom:2px;border:1px solid transparent}
.rl:hover{background:var(--hover)}
.rl.on{background:var(--panel2);border-color:var(--line2)}
.rl-1{display:flex;align-items:center;gap:8px;font:500 12.5px var(--mono)}
.rl-1 .t{margin-left:auto;font:400 11.5px Inter,sans-serif;color:var(--dim)}
.rl-2{color:var(--mut);font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px;padding-left:15px}
.dot{width:7px;height:7px;border-radius:50%;background:var(--dim);flex:none}
.dot.done{background:var(--g)}
.dot.error{background:var(--red)}
.dot.stale{background:var(--amber)}
.dot.live{background:var(--g);box-shadow:0 0 0 0 var(--g-line);animation:pulse 1.6s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(127,238,100,.55)}70%{box-shadow:0 0 0 7px rgba(127,238,100,0)}100%{box-shadow:0 0 0 0 rgba(127,238,100,0)}}

main{padding:28px 36px 80px;min-width:0}
.page{max-width:1080px}
.eyebrow{font:500 12px var(--mono);color:var(--dim);margin-bottom:6px}
h1{font-size:22px;font-weight:600;letter-spacing:-.015em;margin:0;line-height:1.3}
.lede{color:var(--mut);max-width:680px;margin:8px 0 0}
.sec{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);font-weight:600;margin:30px 0 10px}

/* panels */
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px}
.panel-h{display:flex;align-items:center;gap:10px;padding:12px 16px;border-bottom:1px solid var(--line);font-weight:500;font-size:13.5px}
.panel-h .r{margin-left:auto}
.panel-b{padding:16px}

/* form */
.lbl{display:block;font-size:12.5px;color:var(--mut);margin-bottom:6px;font-weight:500}
textarea,select{width:100%;background:var(--bg);border:1px solid var(--line2);border-radius:7px;color:var(--txt);
  font:inherit;padding:10px 12px;outline:none;transition:border-color .15s}
textarea{min-height:84px;resize:vertical}
textarea:focus,select:focus{border-color:var(--g-line)}
.form-row{display:grid;grid-template-columns:240px 1fr;gap:16px;margin-top:14px;align-items:end}
.toggle{display:flex;align-items:center;gap:10px;color:var(--mut);font-size:13px;cursor:pointer;padding:9px 0}
.toggle input{accent-color:var(--g);width:15px;height:15px}
.form-f{display:flex;align-items:center;gap:12px;border-top:1px solid var(--line);padding:12px 16px}
.form-f .hint{color:var(--dim);font-size:12.5px}
.form-f .btn{margin-left:auto}

/* how it works */
.how{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.how > div{background:var(--panel);padding:16px}
.how .n{font:500 11.5px var(--mono);color:var(--dim)}
.how .t{font-weight:600;margin:4px 0 4px;display:flex;align-items:center;gap:8px}
.how .d{color:var(--mut);font-size:13px}

/* run header */
.run-h{display:flex;align-items:flex-start;gap:20px}
.run-h .l{flex:1;min-width:0}
.badge{display:inline-flex;align-items:center;gap:7px;font-size:12.5px;font-weight:500;border-radius:999px;padding:4px 11px;
  border:1px solid var(--line2);white-space:nowrap}
.badge.done{color:var(--g);border-color:var(--g-line);background:var(--g-soft)}
.badge.error{color:var(--red);border-color:rgba(255,97,97,.35);background:var(--red-soft)}
.badge.live{color:var(--txt)}
.badge.stale{color:var(--amber);border-color:rgba(245,196,81,.35);background:rgba(245,196,81,.08)}
.seg.stale .bar{background:var(--amber)}
.meta{display:flex;flex-wrap:wrap;gap:6px 22px;margin-top:12px;color:var(--mut);font-size:13px}
.meta b{color:var(--txt);font-weight:500}

/* pipeline */
.pipe{display:grid;grid-template-columns:repeat(6,1fr);gap:16px;margin-top:22px}
.seg{padding-top:10px;position:relative}
.seg .bar{height:3px;border-radius:2px;background:var(--line2);overflow:hidden;position:relative}
.seg.done .bar{background:var(--g)}
.seg.err .bar{background:var(--red)}
.seg.live .bar:after{content:'';position:absolute;inset:0;width:40%;background:var(--g);border-radius:2px;animation:slide 1.3s ease-in-out infinite}
@keyframes slide{0%{left:-40%}100%{left:100%}}
.seg-t{display:flex;align-items:baseline;gap:6px;margin-top:9px;font-weight:500;font-size:13px}
.seg.todo .seg-t{color:var(--dim)}
.seg-t .s{margin-left:auto;font:400 11.5px var(--mono);color:var(--mut)}
.seg-p{font:400 11.5px var(--mono);color:var(--dim);margin-top:1px}
.seg.done .seg-p,.seg.live .seg-p{color:var(--mut)}

/* tabs */
.tabs{display:flex;gap:2px;border-bottom:1px solid var(--line);margin:26px 0 20px}
.tab{padding:9px 12px;color:var(--mut);font-size:13.5px;font-weight:500;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px;
  background:none;border-top:0;border-left:0;border-right:0;font-family:inherit}
.tab:hover{color:var(--txt)}
.tab.on{color:var(--txt);border-bottom-color:var(--g)}
.tab:disabled{color:var(--dim);cursor:default}

/* metrics */
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.metric{background:var(--panel);padding:14px 16px}
.metric .k{font-size:12px;color:var(--mut)}
.metric .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:2px;letter-spacing:-.01em}
.metric .v small{font-size:12.5px;color:var(--dim);font-weight:400;margin-left:4px}

.callout{border:1px solid var(--line);border-left:2px solid var(--g);background:var(--panel);border-radius:8px;padding:12px 16px;margin-top:14px}
.callout .k{font-size:12px;color:var(--mut);margin-bottom:3px}
.callout.err{border-left-color:var(--red)}
.callout.err .k{color:var(--red)}

/* results */
.res{display:grid;grid-template-columns:minmax(150px,1.1fr) 1.5fr 1.5fr 70px;align-items:center}
.res > div{padding:9px 16px;border-bottom:1px solid var(--line)}
.res .hd{font-size:11.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em;font-weight:600;padding-top:10px;padding-bottom:8px}
.res .m{font:500 12.5px var(--mono);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tag{font:500 10.5px var(--mono);color:var(--blue);border:1px solid rgba(108,182,255,.35);border-radius:4px;padding:0 5px;margin-left:6px}
.ci{display:flex;align-items:center;gap:10px}
.ci .tr{flex:1;height:8px;background:var(--panel2);border-radius:4px;position:relative}
.ci .fl{position:absolute;left:0;top:0;bottom:0;background:var(--g);border-radius:4px;opacity:.9}
.ci .fl.exp{background:var(--blue)}
.ci .rg{position:absolute;top:-3px;bottom:-3px;border-left:1px solid var(--mut);border-right:1px solid var(--mut)}
.ci .rg:after{content:'';position:absolute;left:0;right:0;top:50%;border-top:1px solid var(--mut)}
.ci .v{width:38px;text-align:right;font:500 12.5px var(--mono);font-variant-numeric:tabular-nums}
.delta{font:500 12.5px var(--mono);text-align:right}
.delta.up{color:var(--g)}.delta.down{color:var(--red)}
.res-f{display:flex;flex-wrap:wrap;gap:8px 24px;padding:12px 16px;font-size:13px;color:var(--mut)}
.res-f b{color:var(--txt);font-weight:500}
.flip{display:flex;align-items:center;gap:8px}
.flip .mono{color:var(--txt);font-size:12.5px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--dim)}
.legend i{display:inline-block;width:14px;height:8px;border-radius:2px;background:var(--g);margin-right:6px;vertical-align:middle}
.legend .ci-k{display:inline-block;width:14px;height:8px;border-left:1px solid var(--mut);border-right:1px solid var(--mut);position:relative;margin-right:6px;vertical-align:middle}
.legend .ci-k:after{content:'';position:absolute;left:0;right:0;top:50%;border-top:1px solid var(--mut)}

.plots{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.plots figure{margin:0;background:#fff;border-radius:8px;overflow:hidden;border:1px solid var(--line)}
.plots img{width:100%;display:block}
.plots figcaption{background:var(--panel);color:var(--mut);font:12px var(--mono);padding:8px 12px;border-top:1px solid var(--line)}

/* spec + logs */
.kv{display:grid;grid-template-columns:200px 1fr}
.kv > div{padding:9px 16px;border-bottom:1px solid var(--line);font-size:13px}
.kv > div:nth-child(odd){color:var(--mut)}
.kv > div:nth-child(even){font-family:var(--mono);font-size:12.5px;word-break:break-word}
.kv > div:nth-last-child(-n+2){border-bottom:0}
pre.code{margin:0;padding:14px 16px;font:12.5px/1.6 var(--mono);color:#d6d6d6;overflow:auto;background:var(--bg);border-radius:0 0 10px 10px}
.logs{font:12.5px/1.7 var(--mono);padding:10px 0}
.logs .ln{display:grid;grid-template-columns:96px 120px 64px 1fr;gap:12px;padding:1px 16px}
.logs .ln:hover{background:var(--hover)}
.logs .ts{color:var(--dim)}
.logs .st{color:var(--g)}
.logs .st.err{color:var(--red)}
.logs .dt{color:var(--mut);text-align:right}
.logs .x{color:var(--mut);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* markdown */
.md{max-width:760px;font-size:14.5px;line-height:1.65;color:#dcdcdc}
.md h2{font-size:17px;color:var(--txt);margin:26px 0 8px;font-weight:600;letter-spacing:-.01em}
.md h3{font-size:15px;color:var(--txt);margin:20px 0 6px;font-weight:600}
.md h4{font-size:14px;color:var(--txt);margin:16px 0 4px}
.md h2:first-child,.md h3:first-child{margin-top:0}
.md p{margin:8px 0}
.md ul,.md ol{margin:6px 0;padding-left:22px}.md li{margin:3px 0}
.md code{font:12.5px var(--mono);background:var(--panel2);border:1px solid var(--line2);border-radius:4px;padding:1px 5px}
.md pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:12px 14px;overflow:auto}
.md pre code{border:0;background:none;padding:0}
.md table{border-collapse:collapse;margin:12px 0;font-size:13px;font-variant-numeric:tabular-nums;display:block;overflow:auto}
.md th,.md td{border-bottom:1px solid var(--line);padding:7px 14px 7px 0;text-align:left}
.md th{color:var(--mut);font-weight:500;font-size:12.5px}
.md hr{border:0;border-top:1px solid var(--line);margin:20px 0}
.empty{color:var(--dim);font-size:13px;padding:16px}

@media(max-width:980px){.layout{grid-template-columns:1fr}.side{position:static;height:auto;max-height:260px}
  .pipe{grid-template-columns:repeat(3,1fr)}.metrics{grid-template-columns:repeat(2,1fr)}.how{grid-template-columns:1fr}
  .plots{grid-template-columns:1fr}.form-row{grid-template-columns:1fr}main{padding:22px 18px 60px}}
</style></head>
<body>
<header class="top">
  <a class="brand" href="#"><span class="mark"><i></i></span>Contamination Lab</a>
  <nav class="crumbs" id="crumbs"></nav>
  <div class="top-r"><span class="chip g">built on Modal</span><a class="btn ghost" href="#">+ New run</a></div>
</header>
<div class="layout">
  <aside class="side"><div class="side-h"><span>Runs</span><span id="rc"></span></div><div id="runs"></div></aside>
  <main><div class="page" id="main"></div></main>
</div>
<script>
const STAGES=[
 {t:'Plan',p:'Model API',d:'An LLM designs the experiment: task, sizes, generators, budget. It can also write a brand-new puzzle generator.'},
 {t:'Generate',p:'Function + Sandbox',d:'Fresh items from each generator. Agent-written code runs in a Sandbox. Anything matching the real training set is dropped.'},
 {t:'Evaluate',p:'.starmap fan-out',d:'items × models × prompt versions, fanned out in parallel: one container per model, all calls through Model APIs.'},
 {t:'Verify',p:'Sandbox',d:'Every answer is parsed and checked by the harness verifiers inside a throwaway Sandbox.'},
 {t:'Analyze',p:'Function',d:'Paired bootstrap: accuracy per item set, generator gap, difference-in-differences, ranking flips.'},
 {t:'Report',p:'Model API',d:'One agent writes the report from the statistics only; a second one audits the methods.'}];
const IDX={planning:0,planned:0,generating:1,generated:1,evaluating:2,evaluated:2,
  verifying:3,verified:3,analyzing:4,analyzed:4,reporting:5,done:6};
const LIVE={planning:'Designing the experiment',planned:'Experiment planned',generating:'Generating items',
  generated:'Items generated',evaluating:'Models are answering',evaluated:'Answers collected',
  verifying:'Verifying answers in a Sandbox',verified:'Answers verified',analyzing:'Bootstrapping statistics',
  analyzed:'Statistics ready',reporting:'Writing report and methods audit'};
const EXPOSED=['deepseek-v41-flash','glm-53-flash','inkling-2-small','countdown-rl-3b','synlogic-7b'];
const S={runs:[],run:null,id:null,tab:'overview',timer:null,md:{}};
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>x==null?'—':Math.round(x*100)+'%';
const num=x=>x==null?'—':Number(x).toLocaleString();
function dur(sec){if(sec==null||isNaN(sec))return '';if(sec<60)return Math.max(0,Math.round(sec))+'s';
  const m=Math.floor(sec/60),s=Math.round(sec%60);return m<60?m+'m '+s+'s':Math.floor(m/60)+'h '+(m%60)+'m';}
function ago(ts){if(!ts)return '';const s=(Date.now()-Date.parse(ts))/1000;
  if(s<60)return 'now';if(s<3600)return Math.floor(s/60)+'m ago';if(s<86400)return Math.floor(s/3600)+'h ago';return Math.floor(s/86400)+'d ago';}
const STALE_MIN=20;
function staleMin(stage,updated){if(stage==='done'||stage==='error'||!updated)return 0;
  const m=(Date.now()-Date.parse(updated))/60000;return m>STALE_MIN?Math.floor(m):0;}
function lastTs(s){const ev=s.events||[];return ev.length?ev[ev.length-1].ts:null;}
function stClass(stage,updated){return stage==='done'?'done':stage==='error'?'error':staleMin(stage,updated)?'stale':'live';}

/* ---------- markdown ---------- */
function md(src){
  const inline=s=>esc(s).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\*\*(.+?)\*\*/g,'<b>$1</b>')
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*/g,'$1<i>$2</i>');
  const L=String(src||'').replace(/\r/g,'').split('\n');let o='',list=null,tbl=false,code=false;
  const close=()=>{if(list){o+='</'+list+'>';list=null;}if(tbl){o+='</table>';tbl=false;}};
  for(const ln of L){
    if(/^\s*```/.test(ln)){if(code){o+='</code></pre>';code=false;}else{close();o+='<pre><code>';code=true;}continue;}
    if(code){o+=esc(ln)+'\n';continue;}
    if(/^\s*\|.*\|\s*$/.test(ln)){
      if(/^\s*\|[\s:\-|]+\|\s*$/.test(ln))continue;
      const cells=ln.trim().replace(/^\||\|$/g,'').split('|').map(c=>inline(c.trim()));
      if(!tbl){close();o+='<table><tr>'+cells.map(c=>'<th>'+c+'</th>').join('')+'</tr>';tbl=true;}
      else o+='<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>';continue;}
    if(tbl){o+='</table>';tbl=false;}
    let m;
    if(m=ln.match(/^(#{1,4})\s+(.*)/)){close();const h=Math.min(4,m[1].length+1);o+='<h'+h+'>'+inline(m[2])+'</h'+h+'>';continue;}
    if(/^\s*(---|\*\*\*)\s*$/.test(ln)){close();o+='<hr>';continue;}
    if(m=ln.match(/^\s*[-*]\s+(.*)/)){if(list!=='ul'){close();o+='<ul>';list='ul';}o+='<li>'+inline(m[1])+'</li>';continue;}
    if(m=ln.match(/^\s*\d+[.)]\s+(.*)/)){if(list!=='ol'){close();o+='<ol>';list='ol';}o+='<li>'+inline(m[1])+'</li>';continue;}
    if(ln.trim()===''){close();continue;}
    close();o+='<p>'+inline(ln)+'</p>';}
  if(code)o+='</code></pre>';close();return o;}

/* ---------- data helpers ---------- */
function stages(s){
  const ev=(s.events||[]).filter(e=>e.stage in IDX),t=e=>Date.parse(e.ts);
  let cur;
  if(s.stage==='done')cur=6;
  else if(s.stage==='error'){const last=ev[ev.length-1];cur=last?IDX[last.stage]+(/ed$/.test(last.stage)?1:0):0;cur=Math.min(cur,5);}
  else cur=IDX[s.stage]!=null?IDX[s.stage]:0;
  return STAGES.map((st,j)=>{
    const a=ev.find(e=>IDX[e.stage]===j),b=ev.find(e=>IDX[e.stage]>j);
    let sec=null;if(a&&b)sec=(t(b)-t(a))/1000;else if(a&&j===cur&&s.stage!=='error'&&!staleMin(s.stage,lastTs(s)))sec=(Date.now()-t(a))/1000;
    const state=j<cur?'done':j===cur?(s.stage==='error'?'err':staleMin(s.stage,lastTs(s))?'stale':'live'):'todo';
    return {...st,state,sec,skipped:state==='done'&&!a};});}
function wall(s){const ev=s.events||[];if(!ev.length)return null;
  const a=Date.parse(ev[0].ts),b=(s.stage==='done'||s.stage==='error'||staleMin(s.stage,lastTs(s)))?Date.parse(ev[ev.length-1].ts):Date.now();return (b-a)/1000;}

/* ---------- sidebar ---------- */
function renderRuns(){
  $('rc').textContent=S.runs.length||'';
  $('runs').innerHTML=S.runs.map(r=>'<a class="rl'+(r.run_id===S.id?' on':'')+'" href="#run='+r.run_id+'">'+
    '<div class="rl-1"><span class="dot '+stClass(r.stage,r.updated)+'"></span>'+esc(r.run_id)+
    '<span class="t">'+esc(r.task||'')+(r.started?' · '+ago(r.started):'')+'</span></div>'+
    '<div class="rl-2">'+esc(r.claim)+'</div></a>').join('')||'<div class="empty">No runs yet.</div>';}
async function loadRuns(){try{S.runs=await (await fetch('/runs')).json();}catch(e){S.runs=[];}renderRuns();}

/* ---------- new run ---------- */
function viewNew(){
  $('crumbs').innerHTML='<span class="sep">/</span><span>runs</span><span class="sep">/</span><span class="cur">new</span>';
  $('main').innerHTML=
  '<div class="eyebrow">new experiment</div><h1>Is that benchmark score real?</h1>'+
  '<p class="lede">State a claim about benchmark contamination. An agent plans the experiment, generates fresh puzzles '+
  'checked against the real training data, runs a panel of models in parallel on Modal, verifies every answer, '+
  'and returns statistics with a methods audit. A run takes about 4 minutes.</p>'+
  '<div class="panel" style="margin-top:22px"><div class="panel-b">'+
  '<label class="lbl" for="c">Claim</label>'+
  '<textarea id="c">Models that trained on Countdown-style puzzles show inflated puzzle-benchmark scores.</textarea>'+
  '<div class="form-row"><div><label class="lbl" for="t">Task</label><select id="t">'+
  '<option value="">Let the planner choose</option><option value="countdown">Countdown · arithmetic</option>'+
  '<option value="futoshiki">Futoshiki · grid logic</option></select></div>'+
  '<label class="toggle"><input type="checkbox" id="x"> Include models trained on the task (self-hosted with vLLM on GPU)</label></div>'+
  '</div><div class="form-f"><span class="hint mono">POST /runs</span>'+
  '<button class="btn" id="go">Run experiment →</button></div></div>'+
  '<div class="sec">What happens in a run</div><div class="how">'+
  STAGES.map((s,i)=>'<div><div class="n">0'+(i+1)+'</div><div class="t">'+s.t+'<span class="chip">'+s.p+'</span></div>'+
    '<div class="d">'+s.d+'</div></div>').join('')+'</div>';
  $('go').onclick=start;}
async function start(){
  const b=$('go');b.disabled=true;b.textContent='Starting…';
  const body={claim:$('c').value},t=$('t').value,x=$('x').checked;
  if(t||x){body.spec={};if(t)body.spec.task=t;if(x)body.spec.models=EXPOSED;}
  try{const r=await fetch('/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const {run_id}=await r.json();S.tab='overview';location.hash='run='+run_id;loadRuns();}
  catch(e){b.disabled=false;b.textContent='Run experiment →';}}

/* ---------- run view ---------- */
function ciBar(r){if(!r)return '<div class="dim mono">—</div>';
  const lo=Math.max(0,r.ci_low??r.acc),hi=Math.min(1,r.ci_high??r.acc);
  return '<div class="ci"><div class="tr"><div class="fl'+(r.role==='exposed'?' exp':'')+'" style="width:'+(r.acc*100)+'%"></div>'+
    (hi>lo?'<div class="rg" style="left:'+(lo*100)+'%;width:'+((hi-lo)*100)+'%"></div>':'')+
    '</div><span class="v" title="95% CI '+pct(lo)+'–'+pct(hi)+'">'+pct(r.acc)+'</span></div>';}
function resultPanel(key,r){
  const [task,ver]=key.split(':'),sets=r.sets||[];
  const models=[...new Set(sets.map(x=>x.model))];
  const get=(m,set)=>sets.find(x=>x.model===m&&x.set===set);
  if(!models.length)return '';
  let rows=models.map(m=>{const a=get(m,'G1'),b=get(m,'gold'),role=(a||b||{}).role;
    const d=a&&b?b.acc-a.acc:null;
    return '<div class="m" title="'+esc(m)+'">'+esc(m)+(role==='exposed'?'<span class="tag">exposed</span>':'')+'</div>'+
      '<div>'+ciBar(a)+'</div><div>'+ciBar(b)+'</div>'+
      '<div class="delta '+(d==null?'':d>0.005?'up':d<-0.005?'down':'')+'">'+(d==null?'—':(d>0?'+':'')+Math.round(d*100))+'</div>';}).join('');
  const flips=r.ranking_flips||[],did=r.did||[];
  const flipHtml=flips.length?flips.map(f=>'<span class="flip"><span class="mono">'+esc(f.model_a)+' ⇄ '+esc(f.model_b)+'</span>'+
    '<span class="dim">swap in '+Math.round((f.swap_share_in_bootstrap||0)*100)+'% of resamples</span></span>').join('')
    :'<span>No ranking flips across '+(r.n_flip_pairs||0)+' model pairs</span>';
  const didHtml=did.length?did.map(d=>'<span><b>DiD</b> '+esc(d.exposed)+' vs '+esc(d.versus)+': '+esc(d.verdict)+'</span>').join('')
    :'<span class="dim">DiD needs a model trained on the task in the panel</span>';
  return '<div class="panel" style="margin-top:14px"><div class="panel-h"><span class="mono">'+esc(task)+'</span>'+
    '<span class="chip">'+esc(ver)+' prompt</span><span class="r legend"><span><i></i>accuracy</span><span><span class="ci-k"></span>95% CI</span></span></div>'+
    '<div class="res"><div class="hd">Model</div><div class="hd">Static benchmark · G1</div><div class="hd">Held-out · gold</div>'+
    '<div class="hd" style="text-align:right">Δ pts</div>'+rows+'</div>'+
    '<div class="res-f">'+flipHtml+didHtml+'</div></div>';}
function overview(s){
  const g=s.generation||{},ag=g.agent_generator,live=s.stage!=='done'&&s.stage!=='error';
  let h='';
  if(live&&staleMin(s.stage,lastTs(s)))h+='<div class="callout" style="margin-top:0;margin-bottom:14px;border-left-color:var(--amber)"><div class="k" style="color:var(--amber)">Run stalled</div>'+
    'Last update was during <span class="mono">'+esc(s.stage)+'</span>, '+ago(lastTs(s))+'. The worker was probably stopped (a redeploy with <span class="mono">modal app stop</span> kills in-flight runs). Start a new run.</div>';
  if(s.stage==='error')h+='<div class="callout err" style="margin-top:0;margin-bottom:14px"><div class="k">Run failed</div><div class="mono" style="font-size:12.5px">'+esc(s.error||'unknown error')+'</div></div>';
  h+='<div class="metrics">'+
    [['Items',num(s.n_items)],['Dropped · in training set',num(g.dropped_in_training_set)],
     ['Model calls',num(s.n_responses)],['Answers scored',num(s.n_scored)],
     ['Wall time',dur(wall(s))||'—']].map(([k,v])=>'<div class="metric"><div class="k">'+k+'</div><div class="v">'+v+'</div></div>').join('')+'</div>';
  const hyp=(s.spec||{}).hypothesis;
  if(hyp)h+='<div class="callout"><div class="k">Hypothesis · from the planner</div>'+esc(hyp)+'</div>';
  if(ag)h+='<div class="callout"><div class="k">Agent-written generator · ran in a Sandbox</div>'+
    (ag.returncode===0?'Exit 0 · <b>'+num(ag.candidates)+'</b> candidate items'+(ag.dropped_in_training_set?' · '+ag.dropped_in_training_set+' dropped as training-set matches':'')+
      ' · <a class="mut" href="javascript:setTab(\'spec\')" style="text-decoration:underline">view code</a>'
     :'<span style="color:var(--red)">Exit '+esc(ag.returncode)+'</span> <span class="mono dim">'+esc((ag.stderr||'').slice(0,200))+'</span>')+'</div>';
  const res=s.results||{};const keys=Object.keys(res);
  if(keys.length){h+='<div class="sec">Results</div><p class="mut" style="margin:-4px 0 0;font-size:13px">'+
    'G1 is what a static benchmark sees: the home generator inside the training range. '+
    'Gold pools items beyond that range and from independent generators. A model whose score drops from G1 to gold was helped by familiarity, not ability.</p>'+
    keys.map(k=>resultPanel(k,res[k])).join('');}
  else if(live&&!staleMin(s.stage,lastTs(s)))h+='<div class="panel" style="margin-top:14px"><div class="empty">'+(LIVE[s.stage]||'Working')+'… results appear here when the run finishes.</div></div>';
  const plots=(s.files||[]).filter(f=>/^plot_.*\.png$/.test(f));
  if(plots.length)h+='<div class="sec">Accuracy vs. size</div><div class="plots">'+plots.map(f=>
    '<figure><img loading="lazy" src="/runs/'+S.id+'/files/'+f+'"><figcaption>'+esc(f)+'</figcaption></figure>').join('')+'</div>';
  return h;}
function specView(s){
  const sp=s.spec||{};const skip=['generator_code','hypothesis'];
  const fmt=v=>Array.isArray(v)?v.join(', '):typeof v==='object'?JSON.stringify(v):String(v);
  let h='<div class="panel"><div class="panel-h">Experiment spec<span class="r chip">spec.json</span></div><div class="kv">'+
    Object.keys(sp).filter(k=>!skip.includes(k)).map(k=>'<div>'+esc(k)+'</div><div>'+esc(fmt(sp[k]))+'</div>').join('')+'</div></div>';
  if(sp.generator_code)h+='<div class="panel" style="margin-top:14px"><div class="panel-h">Agent-written generator'+
    '<span class="r chip g">executed in modal.Sandbox</span></div><pre class="code">'+esc(sp.generator_code)+'</pre></div>';
  return h;}
function logsView(s){
  const ev=s.events||[];if(!ev.length)return '<div class="panel"><div class="empty">No events yet.</div></div>';
  const t0=Date.parse(ev[0].ts);
  return '<div class="panel"><div class="panel-h">Events<span class="r mono dim" style="font-size:12px">status.json · '+ev.length+' events</span></div><div class="logs">'+
    ev.map((e,i)=>{const x={...e};delete x.ts;delete x.stage;
      const extra=Object.keys(x).length?JSON.stringify(x):'';
      const dt=i?'+'+dur((Date.parse(e.ts)-t0)/1000):'';
      return '<div class="ln"><span class="ts">'+esc((e.ts||'').slice(11,19))+'</span><span class="st'+(e.stage==='error'?' err':'')+'">'+esc(e.stage)+'</span>'+
        '<span class="dt">'+dt+'</span><span class="x" title="'+esc(extra)+'">'+esc(extra)+'</span></div>';}).join('')+'</div></div>';}
async function mdView(name){
  const k=S.id+'/'+name;
  if(S.md[k]==null){S.md[k]='';try{const r=await fetch('/runs/'+S.id+'/files/'+name);S.md[k]=r.ok?await r.text():'_Not available._';}catch(e){S.md[k]='_Not available._';}
    if(S.tab!=='overview')renderTab();}
  return '<div class="md">'+(S.md[k]?md(S.md[k]):'<span class="dim">Loading…</span>')+'</div>';}
function setTab(t){S.tab=t;if(S.id)history.replaceState(null,'','#run='+S.id+(t!=='overview'?'&tab='+t:''));document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b.dataset.t===t));renderTab();}
async function renderTab(){
  const s=S.run,el=$('tabc');if(!s||!el)return;
  if(S.tab==='overview')el.innerHTML=overview(s);
  else if(S.tab==='report')el.innerHTML=await mdView('report.md');
  else if(S.tab==='audit')el.innerHTML=await mdView('audit.md');
  else if(S.tab==='spec')el.innerHTML=specView(s);
  else el.innerHTML=logsView(s);}
function viewRun(s){
  const done=s.stage==='done',cls=stClass(s.stage),sp=s.spec||{};
  $('crumbs').innerHTML='<span class="sep">/</span><span>runs</span><span class="sep">/</span><span class="cur mono">'+esc(s.run_id)+'</span>';
  const stl=staleMin(s.stage,lastTs(s));
  const badge=done?'<span class="badge done">✓ Succeeded</span>':s.stage==='error'?'<span class="badge error">✕ Failed</span>':
    stl?'<span class="badge stale" title="Still marked '+esc(s.stage)+', but nothing has been written for '+stl+' minutes. The container was probably stopped (e.g. by modal app stop during a redeploy).">Stalled · no update for '+dur(stl*60)+'</span>':
    '<span class="badge live"><span class="dot live"></span>'+(LIVE[s.stage]||s.stage)+'</span>';
  const first=(s.events||[])[0];
  if(!done&&(S.tab==='report'||S.tab==='audit'))S.tab='overview';
  const tabs=[['overview','Overview'],['report','Report',!done],['audit','Methods audit',!done],['spec','Spec'],['logs','Logs']];
  $('main').innerHTML=
   '<div class="run-h"><div class="l"><div class="eyebrow">run '+esc(s.run_id)+'</div><h1>'+esc(s.claim)+'</h1></div>'+badge+'</div>'+
   '<div class="meta">'+(sp.task?'<span>Task <b class="mono">'+esc(sp.task)+'</b></span>':'')+
   (sp.models?'<span>Models <b>'+sp.models.length+'</b></span>':'')+
   (sp.generators?'<span>Generators <b class="mono">'+esc(sp.generators.join(', '))+'</b></span>':'')+
   (first?'<span>Started <b>'+ago(first.ts)+'</b></span>':'')+'</div>'+
   '<div class="pipe">'+stages(s).map(o=>'<div class="seg '+o.state+'"><div class="bar"></div>'+
     '<div class="seg-t">'+o.t+'<span class="s">'+(o.skipped?'skipped':dur(o.sec))+'</span></div><div class="seg-p">'+o.p+'</div></div>').join('')+'</div>'+
   '<div class="tabs">'+tabs.map(([k,l,dis])=>'<button class="tab'+(S.tab===k?' on':'')+'" data-t="'+k+'"'+(dis?' disabled':'')+
     ' onclick="setTab(\''+k+'\')">'+l+'</button>').join('')+'</div><div id="tabc"></div>';
  renderTab();}
async function poll(){
  if(!S.id)return;
  try{const r=await fetch('/runs/'+S.id);if(!r.ok){$('main').innerHTML='<div class="empty">Run '+esc(S.id)+' not found.</div>';return;}
    const s=await r.json();const was=S.run&&S.run.stage;S.run=s;viewRun(s);
    if(s.stage==='done'||s.stage==='error'){clearInterval(S.timer);S.timer=null;if(was&&was!==s.stage)loadRuns();}}
  catch(e){}}
function route(){
  clearInterval(S.timer);S.timer=null;
  const m=location.hash.match(/run=([\w-]+)/);
  const tm=location.hash.match(/tab=(\w+)/);
  if(m){if(S.id!==m[1]){S.id=m[1];S.run=null;S.tab=tm?tm[1]:'overview';$('main').innerHTML='<div class="empty">Loading run…</div>';}
    poll().then(()=>{if(S.run&&S.run.stage!=='done'&&S.run.stage!=='error'&&!staleMin(S.run.stage,lastTs(S.run)))S.timer=setInterval(poll,4000);});}
  else{S.id=null;S.run=null;viewNew();}
  renderRuns();}
window.addEventListener('hashchange',route);
loadRuns();route();setInterval(loadRuns,20000);
</script>
</body></html>"""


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
                ev = s.get("events") or [{}]
                out.append({"run_id": d.name, "stage": s.get("stage"),
                            "claim": (s.get("claim") or "")[:80],
                            "task": (s.get("spec") or {}).get("task"),
                            "started": ev[0].get("ts"), "updated": ev[-1].get("ts")})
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
