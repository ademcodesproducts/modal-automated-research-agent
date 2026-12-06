"""Canonical hashes of the exposed models' actual training puzzles, so eval items never repeat one.

Without this, fresh draws collide with training rows: 21 of 50 fresh 3-number Countdown items were
verbatim rows of Countdown-Tasks-3to4. Parquets are downloaded once onto the runs Volume
(/runs/cache) so every subsequent run reuses them.
"""

import json
from pathlib import Path

import pandas as pd
import requests

import config
import items


def _countdown_puzzles(df):
    numcol = "nums" if "nums" in df.columns else "numbers"
    for _, row in df.iterrows():
        yield items.canonical_countdown(list(row[numcol]), row["target"])


def _synlogic_futoshiki_puzzles(df):
    for source, extra in zip(df["data_source"], df["extra_info"]):
        if source != "futoshiki":
            continue
        game = json.loads(extra["game_data_str"])
        meta, answer = game["metadata"], game["answer"]
        if isinstance(answer, str):
            answer = json.loads(answer)
        givens = [(r, c, answer[r][c]) for r, c in meta["prefilled_coords"]]
        lt = [(a, b) if sign == "<" else (b, a) for a, b, sign in meta["constraints"]]
        yield items.canonical_futoshiki(meta["grid_size"], givens, lt)


READERS = {"countdown": _countdown_puzzles, "futoshiki": _synlogic_futoshiki_puzzles}


def training_hashes(task, cache_dir):
    """Set of canonical hashes for every training puzzle of the task's exposed model."""
    spec = config.TRAINING_SETS.get(task)
    if spec is None:
        return set()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{task}_train_hashes.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    pq = cache_dir / f"{task}_train.parquet"
    if not pq.exists():
        r = requests.get(spec["url"], timeout=600)
        r.raise_for_status()
        pq.write_bytes(r.content)
    df = pd.read_parquet(pq)
    hashes = {items.canonical_hash(task, p) for p in READERS[task](df)}
    cache.write_text(json.dumps(sorted(hashes)))
    return hashes
