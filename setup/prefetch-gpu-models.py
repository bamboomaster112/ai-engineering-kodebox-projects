"""Download the phase 8 Hugging Face weights ahead of time (network only, no GPU), so paid GPU time
is not spent waiting on downloads. Only the files the code loads are fetched (fp16 SDXL, safetensors).

    ~/aidesk-gpu/venv/bin/python setup/prefetch-gpu-models.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

PINS = json.loads((Path(__file__).resolve().parents[1] / "config" / "image-models.json").read_text())
SDXL = ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]
JOBS = {
    "stabilityai/stable-diffusion-xl-base-1.0": SDXL,
    "madebyollin/sdxl-vae-fp16-fix": ["config.json", "diffusion_pytorch_model.safetensors"],
    "CompVis/stable-diffusion-safety-checker": ["*.json", "*.safetensors"],
    "Qwen/Qwen3-1.7B": ["*.json", "*.safetensors", "*.txt", "LICENSE"],
}

for repo, patterns in JOBS.items():
    t0 = time.time()
    path = snapshot_download(repo, revision=PINS.get(repo, "main"), allow_patterns=patterns)
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9
    print(f"{repo}: {size:.2f} GB in {time.time() - t0:.0f} s")
