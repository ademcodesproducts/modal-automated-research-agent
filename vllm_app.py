"""Exposed models, self-hosted on Modal GPUs behind vLLM's OpenAI-compatible server.

These are the models that actually trained on the home distribution — the piece shared
Model API endpoints cannot provide (Modal's endpoint library has no Qwen2.5 base arch).
Deploy:  modal deploy vllm_app.py
Each function gets its own *.modal.run URL; MODEL_ENDPOINTS in config.py points at them.
Scale-to-zero between runs: GPU is only billed while requests are in flight (plus the
scaledown window), and weights persist in the HF cache Volume for fast cold starts.
"""

import modal

MODELS = {
    # philschmid's mini-R1: GRPO from Qwen2.5-3B-Instruct on 45k rows of Countdown-Tasks-3to4.
    # Revision pins the final weights (450 steps); same revision as the WSL2 harness eval.
    "countdown": {
        "hf_id": "philschmid/qwen-2.5-3b-r1-countdown",
        "revision": "099c0f8cbfc522e7c3a476edfb749f576b164539",
        "served_name": "countdown-rl-3b",
        "max_model_len": 8192,
    },
    # SynLogic-7B: trained on SynLogic-Easy, whose Futoshiki rows are all 4x4 — the home
    # generator for the futoshiki task.
    "synlogic": {
        "hf_id": "MiniMaxAI/SynLogic-7B",
        "revision": None,
        "served_name": "synlogic-7b",
        "max_model_len": 8192,
    },
}

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.33.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf-cache"})
)

app = modal.App("exposed-models")
hf_cache = modal.Volume.from_name("exposed-models-hf-cache", create_if_missing=True)
api_secret = modal.Secret.from_name("vllm-api-key")

PORT = 8000


def _serve(cfg):
    import os
    import subprocess

    cmd = [
        "vllm", "serve", cfg["hf_id"],
        "--served-model-name", cfg["served_name"],
        "--port", str(PORT),
        "--api-key", os.environ["VLLM_API_KEY"],
        "--max-model-len", str(cfg["max_model_len"]),
        "--gpu-memory-utilization", "0.9",
        "--disable-log-requests",
    ]
    if cfg["revision"]:
        cmd += ["--revision", cfg["revision"]]
    subprocess.Popen(cmd)


@app.function(image=vllm_image, gpu="T4", volumes={"/hf-cache": hf_cache},
              secrets=[api_secret], timeout=3600, scaledown_window=900)
@modal.web_server(port=PORT, startup_timeout=900)
def countdown():
    _serve(MODELS["countdown"])


@app.function(image=vllm_image, gpu="T4", volumes={"/hf-cache": hf_cache},
              secrets=[api_secret], timeout=3600, scaledown_window=900)
@modal.web_server(port=PORT, startup_timeout=900)
def synlogic():
    _serve(MODELS["synlogic"])
