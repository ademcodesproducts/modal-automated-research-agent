"""Runs inside a Modal Sandbox: clones SynLogic and generates Futoshiki candidates.

    python /lab/synlogic_driver.py <spec.json> <candidates.jsonl>

spec.json: {"repo": url, "commit": sha-or-null, "cells": [{"size","level"}], "per_cell": int,
            "seed_base": int}
Each output row: {"size","level","seed","puzzle","answer","native_text","native","commit"} —
puzzle is the canonical form; solvability/dedup happen in the orchestrator, same as every
other generator.
"""

import json
import subprocess
import sys

sys.path.insert(0, "/lab")


def main(spec_path, out_path):
    spec = json.loads(open(spec_path).read())
    subprocess.run(["git", "clone", "--quiet", spec["repo"], "/synlogic"], check=True)
    if spec.get("commit"):
        p = subprocess.run(["git", "-C", "/synlogic", "checkout", "--quiet", spec["commit"]],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print("checkout failed, staying on HEAD:", p.stderr.strip()[:200])
    commit = subprocess.check_output(["git", "-C", "/synlogic", "rev-parse", "HEAD"],
                                     text=True).strip()

    import config
    config.SYNLOGIC_DIR = "/synlogic"
    import gen_futoshiki

    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for cell in spec["cells"]:
            size, level = cell["size"], cell["level"]
            kept, attempts = 0, 0
            seed = spec["seed_base"] + size * 10000 + level * 1000
            while kept < spec["per_cell"] and attempts < spec["per_cell"] * 20:
                attempts += 1
                seed += 1
                try:
                    raw = gen_futoshiki.generate_synlogic(size, level, seed)
                except Exception as e:
                    print(f"cell ({size},{level}) draw failed: {type(e).__name__}: {e}")
                    if attempts == 1:
                        raise   # a systematic failure (e.g. import error) should not be silent
                    continue
                out.write(json.dumps({"size": size, "level": level, "seed": seed,
                                      "commit": f"synlogic@{commit}", **raw}) + "\n")
                kept += 1
                n += 1
            print(f"cell ({size},{level}): kept {kept}/{attempts} draws")
    print(f"total candidates: {n}; synlogic@{commit}")


if __name__ == "__main__":
    main(*sys.argv[1:])
