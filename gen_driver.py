"""Runs inside a Modal Sandbox: executes agent-written generator code and validates output.

    python /lab/gen_driver.py <spec.json> <gen.py> <candidates.jsonl>

Contract for the agent's code: it defines
    draw(size: int, rng: random.Random) -> (numbers: list[int], target: int)
Every candidate is solvability-checked here; unsolvable draws are skipped. Output rows:
{"size", "seed", "numbers", "target", "answer"}  (answer = solver's reference expression)
"""

import importlib.util
import json
import random
import sys

sys.path.insert(0, "/lab")

import solve


def main(spec_path, gen_path, out_path):
    spec = json.loads(open(spec_path).read())
    mod_spec = importlib.util.spec_from_file_location("agent_gen", gen_path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    n_written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for size in spec["sizes"]:
            kept, attempts = 0, 0
            seed = spec["seed_base"] + size * 1000
            while kept < spec["per_size"] and attempts < spec["per_size"] * 10:
                rng = random.Random(seed)
                seed += 1
                attempts += 1
                try:
                    numbers, target = mod.draw(size, rng)
                    numbers = [int(x) for x in numbers]
                    target = int(target)
                except Exception:
                    continue
                if len(numbers) != size or not numbers or target <= 0:
                    continue
                answer = solve.solve_countdown(numbers, target)
                if answer is None:
                    continue
                out.write(json.dumps({"size": size, "seed": seed, "numbers": numbers,
                                      "target": target, "answer": answer}) + "\n")
                kept += 1
                n_written += 1
            print(f"size {size}: kept {kept}/{attempts} draws")
    print(f"total candidates: {n_written}")


if __name__ == "__main__":
    main(*sys.argv[1:])
