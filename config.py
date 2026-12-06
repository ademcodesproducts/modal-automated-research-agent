"""Every setting in one place (adapted from the eval harness config for the Modal app).

No other file hard-codes a model, endpoint URL, range or seed. Changing an experiment means
changing this file only.
"""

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
    },
}

COUNTDOWN_VALUE_RANGE = (1, 99)
COUNTDOWN_TARGET_RANGE = {3: (10, 100), 4: (10, 100), 5: (10, 100), 6: (10, 100)}
COUNTDOWN_USE_ALL_NUMBERS = True

# Only referenced by verify.cross_check against generator repos; unused inside the Modal app.
SYNLOGIC_DIR = ROOT / "external" / "SynLogic"
TINYZERO_DIR = ROOT / "external" / "TinyZero"

# Contamination check: candidate eval items whose canonical hash matches a training row are dropped.
TRAINING_SET_URL = ("https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4"
                    "/resolve/main/data/train-00000-of-00001.parquet")

# ---------------------------------------------------------------- Model APIs

# Shared (pay-per-token) endpoints created with `modal endpoint create --shared`.
# Every model here is "broad": none trained on the Countdown training distribution, so the
# panel measures the generator effect and ranking stability, not a true home advantage.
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
    "models": list(MODEL_ENDPOINTS),
    "prompt_versions": ["native", "canonical"],
    "items_per_cell": 8,
    "samples": 1,
    "max_tokens": 8192,
    "reasoning_effort": "low",
    "seed_base": 1234,
}

# Hard caps so a wild claim cannot burn budget.
SPEC_LIMITS = {"items_per_cell": 12, "samples": 4, "models": 4, "cells": 12}
