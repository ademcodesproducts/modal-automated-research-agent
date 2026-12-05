"""Runs inside a Modal Sandbox: parses and scores raw model responses with our own checkers.

    python /lab/score_sandbox.py <items.jsonl> <responses.jsonl> <scores.jsonl>

Scoring never calls a generator's own verifier, so it cannot differ by generator.
"""

import json
import sys

sys.path.insert(0, "/lab")

import parse
import verify


def main(items_path, responses_path, out_path):
    with open(items_path, encoding="utf-8") as f:
        item_by_id = {it["id"]: it for it in map(json.loads, f) if it}
    n_in, n_out = 0, 0
    with open(responses_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_in += 1
            it = item_by_id.get(rec["item_id"])
            if it is None:
                continue
            answer, status = parse.parse(it["task"], rec["text"], rec["finish_reason"],
                                         n=it["puzzle"].get("n"))
            rec["answer"] = answer
            rec["parse_status"] = status
            rec["correct"] = verify.check_item(it, answer)
            rec["region"] = it["region"]
            rec["size"] = it["params"]["size"]
            rec["level"] = it["params"]["level"]
            rec["generator"] = it["generator"]
            rec["task"] = it["task"]
            fout.write(json.dumps(rec) + "\n")
            n_out += 1
    print(f"scored {n_out}/{n_in} responses")


if __name__ == "__main__":
    main(*sys.argv[1:])
