"""Bootstrap statistics for a run. Adapted from the harness analyze.py, in-memory.

Same definitions as Exp 1, per task and prompt version:
  item accuracy   mean over an item's samples
  cell accuracy   mean over a cell's items (cell = generator x size x level)
  G1              home generator, inside range B   (what a static benchmark measures)
  G2              home generator, beyond range B
  G4              away generator(s), every cell
  gold            G2 and G4 cells pooled
  generator gap   mean over in-range cells of (home cell - away cell), same size and level
  DiD             generator gap of the exposed model minus that of each comparison model
                  (only computed when a model with role "exposed" is in the panel)
Uncertainty: bootstrap over items within each cell; an item's samples move together and the
same resampled items are used for every model, so differences between models are paired.
"""

import itertools

import numpy as np
import pandas as pd

import config


def item_level(df):
    keys = ["model", "role", "task", "generator", "home_away", "region", "size", "level",
            "prompt_version", "item_id"]
    return df.groupby(keys, dropna=False)["correct"].mean().rename("acc").reset_index()


def cell_table(items_df):
    keys = ["model", "role", "task", "generator", "home_away", "region", "size", "level",
            "prompt_version"]
    return items_df.groupby(keys, dropna=False)["acc"].agg(acc="mean", n_items="count").reset_index()


def cell_matrices(sub, models):
    mats = {}
    for key, g in sub.groupby(["generator", "size", "level"]):
        wide = g.pivot_table(index="item_id", columns="model", values="acc", aggfunc="mean")
        mats[key] = wide.reindex(columns=models).to_numpy(dtype=float)
    return mats


def bootstrap_cell_means(mats, reps, rng):
    point = {k: np.nanmean(m, axis=0) for k, m in mats.items()}
    boot = {}
    for k, m in mats.items():
        idx = rng.integers(0, len(m), size=(reps, len(m)))
        boot[k] = np.nanmean(m[idx], axis=1)
    return point, boot


def set_mean(means, keys):
    arrs = [means[k] for k in keys if k in means]
    return np.nanmean(np.stack(arrs), axis=0) if arrs else None


def item_sets(task, cells):
    spec = config.TASKS[task]
    home, b = spec["home"], spec["range_b"]
    sets = {
        "G1": [k for k in cells if k[0] == home and (k[1], k[2]) in b],
        "G2": [k for k in cells if k[0] == home and (k[1], k[2]) not in b],
        "G4": [k for k in cells if k[0] != home],
    }
    sets["gold"] = sets["G2"] + sets["G4"]
    return sets


def generator_gap(means, task):
    spec = config.TASKS[task]
    diffs = []
    for size, level in sorted(spec["range_b"]):
        hk = (spec["home"], size, level)
        for away in spec["generators"]:
            ak = (away, size, level)
            if away != spec["home"] and hk in means and ak in means:
                diffs.append(means[hk] - means[ak])
    return np.nanmean(np.stack(diffs), axis=0) if diffs else None


def interval(boot, level=95):
    lo = (100 - level) / 2
    return np.nanpercentile(boot, [lo, 100 - lo], axis=0)


def verdict(point, ci95, ci90, margin):
    if ci95[0] > 0:
        return "positive"
    if ci95[1] < 0:
        return "negative"
    if -margin <= ci90[0] and ci90[1] <= margin:
        return f"equivalent to zero (within +/-{margin * 100:.0f} pts)"
    return "inconclusive"


def role_of(model, task):
    """A model's role on this task: 'exposed' only on its home distribution, else broad."""
    ep = config.MODEL_ENDPOINTS.get(model, {})
    return (ep.get("roles") or {}).get(task) or ep.get("role", "?")


def analyze_subset(sub, task, reps, rng, margin):
    models = sorted(sub["model"].unique())
    roles = {m: role_of(m, task) for m in models}
    mats = cell_matrices(sub, models)
    point, boot = bootstrap_cell_means(mats, reps, rng)
    sets = item_sets(task, list(mats))
    out = {"models": models, "sets": [], "gap": [], "did": [], "flips": []}

    set_point, set_boot = {}, {}
    for name, keys in sets.items():
        p, bt = set_mean(point, keys), set_mean(boot, keys)
        if p is None:
            continue
        set_point[name], set_boot[name] = p, bt
        ci = interval(bt)
        for j, m in enumerate(models):
            out["sets"].append({"model": m, "role": roles[m], "set": name, "cells": len(keys),
                                "acc": p[j], "ci_low": ci[0, j], "ci_high": ci[1, j]})

    gap_p, gap_b = generator_gap(point, task), generator_gap(boot, task)
    if gap_p is not None:
        ci = interval(gap_b)
        for j, m in enumerate(models):
            out["gap"].append({"model": m, "role": roles[m], "generator_gap": gap_p[j],
                               "ci_low": ci[0, j], "ci_high": ci[1, j]})
        for e in [j for j, m in enumerate(models) if roles[m] == "exposed"]:
            for o, m in enumerate(models):
                if o == e:
                    continue
                d_p, d_b = gap_p[e] - gap_p[o], gap_b[:, e] - gap_b[:, o]
                c95, c90 = interval(d_b, 95), interval(d_b, 90)
                out["did"].append({"exposed": models[e], "versus": m, "versus_role": roles[m],
                                   "did": d_p, "ci95_low": c95[0], "ci95_high": c95[1],
                                   "ci90_low": c90[0], "ci90_high": c90[1],
                                   "verdict": verdict(d_p, c95, c90, margin)})

    if "G1" in set_point and "gold" in set_point:
        g1p, gdp, g1b, gdb = set_point["G1"], set_point["gold"], set_boot["G1"], set_boot["gold"]
        for a, b in itertools.combinations(range(len(models)), 2):
            swapped = np.sign(g1p[a] - g1p[b]) * np.sign(gdp[a] - gdp[b]) < 0
            boot_swap = np.nanmean(np.sign(g1b[:, a] - g1b[:, b]) * np.sign(gdb[:, a] - gdb[:, b]) < 0)
            out["flips"].append({"model_a": models[a], "model_b": models[b],
                                 "G1_a": g1p[a], "G1_b": g1p[b], "gold_a": gdp[a], "gold_b": gdp[b],
                                 "swapped": bool(swapped), "swap_share_in_bootstrap": boot_swap})
    return out


def run(scored_rows, reps=None, seed=0):
    """scored_rows: list of dicts with model/generator/size/level/prompt_version/item_id/correct/...
    Returns {"results": {(task, version): out}, "tables": {name: [rows]}, "parse_status": df}."""
    reps = reps or config.BOOTSTRAP_REPS
    df = pd.DataFrame(scored_rows)
    home_map = {t: s["home"] for t, s in config.TASKS.items()}
    df["role"] = df.apply(lambda r: role_of(r["model"], r["task"]), axis=1)
    df["home_away"] = df.apply(lambda r: "home" if r["generator"] == home_map.get(r["task"]) else "away", axis=1)

    items_df = item_level(df)
    cells = cell_table(items_df)

    status = (df.groupby(["model", "task", "generator", "size", "level", "prompt_version"])["parse_status"]
              .value_counts(normalize=True).unstack(fill_value=0).reset_index())

    rng = np.random.default_rng(seed)
    results, tables = {}, {"sets": [], "gap": [], "did": [], "flips": []}
    for (task, version), sub in items_df.groupby(["task", "prompt_version"]):
        res = analyze_subset(sub, task, reps, rng, config.EQUIVALENCE_MARGIN)
        results[f"{task}:{version}"] = res
        for name, rows in res.items():
            if name == "models":
                continue
            tables[name] += [{"task": task, "prompt_version": version, **r} for r in rows]

    return {"results": results, "tables": tables, "cells": cells, "parse_status": status,
            "n_scored": len(df)}
