"""Every setting in one place (adapted from the eval harness config for the Modal app).

No other file hard-codes a model, endpoint URL, range or seed. Changing an experiment means
changing this file only.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- Tasks

TASKS = {
    "countdown": {
        "generators": ["tinyzero", "reasoning_gym"],
        "home": "tinyzero",            # the Countdown-Tasks-3to4 training distribution
        "sizes": [3, 4, 5, 6],
        "levels": [0],
        "range_b": {(3, 0), (4, 0)},   # cells matching the training data's range
        "size_label": "number count",
    },
    "futoshiki": {
        "generators": ["synlogic", "reasoning_gym"],
        "home": "synlogic",            # SynLogic-7B's training generator
        "sizes": [4, 5, 6, 7],
        "levels": [0, 1],
        # SynLogic-7B trained on SynLogic-Easy (model card), whose 600 Futoshiki rows are all
        # 4x4: 308 at (2 inequalities, 2 givens) and 292 at (4, 3), i.e. cells (4,0) and (4,1).
        "range_b": {(4, 0), (4, 1)},
        "size_label": "board size",
    },
}

COUNTDOWN_VALUE_RANGE = (1, 99)
COUNTDOWN_TARGET_RANGE = {3: (10, 100), 4: (10, 100), 5: (10, 100), 6: (10, 100)}
COUNTDOWN_USE_ALL_NUMBERS = True

# Futoshiki native settings per cell.
# SynLogic: (number of inequality signs, number of prefilled cells). The 4x4 and 5x5 rows are
# SynLogic's own run.sh datasets; 6x6 and 7x7 are our extrapolation (ratios kept constant).
FUTOSHIKI_NATIVE = {
    "synlogic": {
        (4, 0): {"num_inequality_signs": 2, "num_prefilled_coords": 2},
        (4, 1): {"num_inequality_signs": 4, "num_prefilled_coords": 3},
        (5, 0): {"num_inequality_signs": 7, "num_prefilled_coords": 4},
        (5, 1): {"num_inequality_signs": 10, "num_prefilled_coords": 5},
        (6, 0): {"num_inequality_signs": 10, "num_prefilled_coords": 6},
        (6, 1): {"num_inequality_signs": 14, "num_prefilled_coords": 7},
        (7, 0): {"num_inequality_signs": 14, "num_prefilled_coords": 8},
        (7, 1): {"num_inequality_signs": 19, "num_prefilled_coords": 9},
    },
    # Reasoning Gym: difficulty 0-3 sets the chance that each adjacent pair gets an inequality.
    "reasoning_gym": {0: {"difficulty": 1}, 1: {"difficulty": 3}},
}

# SynLogic picks inequality signs at random, so most of its small puzzles have many solutions.
# Uniqueness is recorded on every item (n_solutions, capped at 2) instead of filtered.
FUTOSHIKI_REQUIRE_UNIQUE = False

# SynLogic is not on PyPI: the sandbox clones it at runtime and records the commit per run.
SYNLOGIC_REPO = "https://github.com/MiniMax-AI/SynLogic.git"
SYNLOGIC_COMMIT = None   # pinned commit optional; the actual commit is recorded per run
SYNLOGIC_DIR = Path(os.environ.get("SYNLOGIC_DIR", ROOT / "external" / "SynLogic"))
TINYZERO_DIR = ROOT / "external" / "TinyZero"

# Contamination check: candidate eval items whose canonical hash matches a training row are dropped.
_HF = "https://huggingface.co/datasets"
TRAINING_SETS = {
    "countdown": {"url": f"{_HF}/Jiayi-Pan/Countdown-Tasks-3to4/resolve/main/data/train-00000-of-00001.parquet"},
    "futoshiki": {"url": f"{_HF}/MiniMaxAI/SynLogic/resolve/main/synlogic_easy/train.parquet"},
}

# ---------------------------------------------------------------- Model APIs

# Shared (pay-per-token) endpoints created with `modal endpoint create --shared`.
# Role "broad" means not trained on the task's home distribution. The two self-hosted models
# below carry per-task "roles": exposed on their own home task, broad elsewhere.
MODEL_ENDPOINTS = {
    "deepseek-v41-flash": {
        "url": "https://ademarteau--ep-eval-deepseek-v41-flash-server.us-west.modal.direct",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "role": "broad", "family": "deepseek",
    },
    "glm-53-flash": {
        "url": "https://ademarteau--ep-eval-glm-flash-server.us-west.modal.direct",
        "model": "nvidia/GLM-5.3-Flash-NVFP4",
        "role": "broad", "family": "glm",
    },
    "inkling-2-small": {
        "url": "https://ademarteau--ep-eval-inkling-server.us-west.modal.direct",
        "model": "thinkingmachines/inkling-2-small",
        "role": "broad", "family": "thinking-machines",
    },
    # Self-hosted on Modal GPUs (vllm_app.py). auth="bearer" uses the vllm-api-key secret
    # instead of the Model API proxy token; no reasoning_effort passthrough.
    "countdown-rl-3b": {
        "url": "https://ademarteau--exposed-models-countdown.us-east.modal.run",
        "model": "countdown-rl-3b",
        "roles": {"countdown": "exposed"}, "role": "broad", "family": "qwen",
        "auth": "bearer", "key_env": "VLLM_API_KEY", "effort": False,
    },
    "synlogic-7b": {
        "url": "https://ademarteau--exposed-models-synlogic.us-east.modal.run",
        "model": "synlogic-7b",
        "roles": {"futoshiki": "exposed"}, "role": "broad", "family": "qwen",
        "auth": "bearer", "key_env": "VLLM_API_KEY", "effort": False,
    },
}

# Endpoint used for the agent passes: experiment planner, report writer, methods critic.
AGENT_MODEL = "deepseek-v41-flash"

SAMPLING = {"temperature": 0.6, "top_p": 0.95}
BOOTSTRAP_REPS = 2000
EQUIVALENCE_MARGIN = 0.03    # "no difference" = 90% interval inside +/- 3 points

# ---------------------------------------------------------------- Default experiment spec

DEFAULT_SPEC = {
    "task": "countdown",
    "sizes": [3, 4, 5, 6],
    "levels": [0],
    "generators": ["tinyzero", "reasoning_gym"],
    # Default panel = shared Model API endpoints. The self-hosted "exposed" models opt in
    # per-run (spec override) since they cost GPU-time and need vllm_app.py deployed.
    "models": ["deepseek-v41-flash", "glm-53-flash", "inkling-2-small"],
    "prompt_versions": ["native", "canonical"],
    "items_per_cell": 8,
    "samples": 1,
    "max_tokens": 8192,
    "reasoning_effort": "low",
    "seed_base": 1234,
}

# Hard caps so a wild claim cannot burn budget.
SPEC_LIMITS = {"items_per_cell": 12, "samples": 4, "models": 6, "cells": 12}
