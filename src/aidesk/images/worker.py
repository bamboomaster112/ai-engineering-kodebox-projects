"""SDXL image worker: text to image on the GPU, listening on 127.0.0.1 only.

Run it with the GPU environment (setup/install-gpu-extras.sh), not AI Desk's own:
    PYTHONPATH=src ~/aidesk-gpu/venv/bin/python -m aidesk.images.worker --port 8003

Design for a 16 GB T4 (no bf16):
- SDXL base 1.0 in fp16, with the fp16-fix VAE: the stock SDXL VAE overflows in fp16 and decodes
  black images.
- One job at a time (a lock), at most 1024x1024 and 40 steps.
- Text in, PNG out: there is no image upload, so it cannot edit photos of real people.
- Every image goes through a safety checker before it leaves; flagged images are dropped, not saved.
- SDXL's invisible watermark stays on (diffusers adds it when invisible-watermark is installed).
- AIDESK_IMAGE_FAKE=1 swaps the model for a tiny generated picture, for tests and machines with no GPU.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import threading
import time
import zlib
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from aidesk.images.policy import NEGATIVE_PROMPT, prompt_violations

MODEL = os.environ.get("AIDESK_SDXL_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
VAE = os.environ.get("AIDESK_SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix")
CHECKER = os.environ.get("AIDESK_IMAGE_CHECKER", "CompVis/stable-diffusion-safety-checker")
FEATURES = os.environ.get("AIDESK_IMAGE_CHECKER_FEATURES", "")  # default: the checker's own preprocessor
PINS = Path(__file__).resolve().parents[3] / "config" / "image-models.json"


def revision(repo: str) -> str:
    """The pinned Hugging Face revision for a repo (config/image-models.json), else "main"."""
    try:
        return str(json.loads(PINS.read_text()).get(repo, "main"))
    except (OSError, ValueError):
        return "main"


def fake_mode() -> bool:
    return os.environ.get("AIDESK_IMAGE_FAKE", "").strip() == "1"


class GenerateIn(BaseModel):
    prompt: str = Field(min_length=3, max_length=500)
    negative_prompt: str = Field(default="", max_length=300)
    steps: int = Field(default=25, ge=1, le=40)
    size: int = Field(default=768)
    guidance: float = Field(default=6.0, ge=0.0, le=12.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)

    @field_validator("size")
    @classmethod
    def _size(cls, v: int) -> int:
        if v not in (512, 640, 768, 896, 1024):
            raise ValueError("size must be one of 512, 640, 768, 896, 1024")
        return v


def png_bytes(pixels, width: int, height: int) -> bytes:
    """Encode an RGB uint8 array as PNG with the standard library only (used in fake mode)."""
    raw = b"".join(b"\x00" + bytes(pixels[y].reshape(-1)) for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


class Engine:
    """Loads the pipeline on first use and runs one generation at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pipe = None
        self.checker = None
        self.features = None
        self.loaded_at: float | None = None
        self.device = "cpu"

    def load(self) -> None:
        if self.pipe is not None or fake_mode():
            return
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        vae = AutoencoderKL.from_pretrained(VAE, revision=revision(VAE), torch_dtype=dtype, use_safetensors=True)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            MODEL, revision=revision(MODEL), vae=vae, torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None, use_safetensors=True)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.checker = StableDiffusionSafetyChecker.from_pretrained(
            CHECKER, revision=revision(CHECKER), torch_dtype=dtype).to(self.device)
        features = FEATURES or CHECKER
        try:
            self.features = CLIPImageProcessor.from_pretrained(features, revision=revision(features))
        except OSError:
            fallback = "openai/clip-vit-base-patch32"
            self.features = CLIPImageProcessor.from_pretrained(fallback, revision=revision(fallback))
        self.pipe = pipe
        self.loaded_at = time.time()

    def unload(self) -> None:
        with self.lock:
            self.pipe = self.checker = self.features = None
            if not fake_mode():
                import gc

                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def generate(self, req: GenerateIn) -> dict:
        seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF
        negative = ", ".join(p for p in (req.negative_prompt, NEGATIVE_PROMPT) if p)
        with self.lock:
            started = time.perf_counter()
            if fake_mode():
                import numpy as np

                rng = np.random.default_rng(seed)
                base = rng.integers(0, 255, size=3, dtype=np.uint8)
                grad = np.linspace(0, 1, req.size, dtype=np.float32)[None, :, None]
                img = (base[None, None, :] * (0.5 + 0.5 * grad)).astype(np.uint8)
                pixels = np.repeat(img, req.size, axis=0)
                data = png_bytes(pixels, req.size, req.size)
                flagged = False
            else:
                import torch

                self.load()
                generator = torch.Generator(device=self.device).manual_seed(seed)
                image = self.pipe(prompt=req.prompt, negative_prompt=negative, num_inference_steps=req.steps,
                                  guidance_scale=req.guidance, width=req.size, height=req.size,
                                  generator=generator).images[0]
                flagged = self._flagged(image)
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                data = buf.getvalue()
            seconds = round(time.perf_counter() - started, 2)
        return {"png": data, "seed": seed, "seconds": seconds, "flagged": flagged}

    def _flagged(self, image) -> bool:
        import numpy as np
        import torch

        inputs = self.features([image], return_tensors="pt").to(self.device)
        pixels = np.array(image)[None, ...].astype(np.float32) / 255.0
        _, flags = self.checker(images=pixels, clip_input=inputs.pixel_values.to(torch.float16 if self.device == "cuda"
                                                                                  else torch.float32))
        return bool(flags[0])

    def status(self) -> dict:
        info = {"model": MODEL, "vae": VAE, "checker": CHECKER, "fake": fake_mode(),
                "revisions": {r: revision(r) for r in (MODEL, VAE, CHECKER)},
                "loaded": self.pipe is not None or fake_mode(), "device": self.device}
        if not fake_mode():
            try:
                import torch

                if torch.cuda.is_available():
                    info["gpu"] = torch.cuda.get_device_name(0)
                    info["vram_used_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            except ImportError:
                info["gpu"] = None
        return info


engine = Engine()
app = FastAPI(title="AI Desk image worker", docs_url=None, redoc_url=None)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **engine.status()}


@app.post("/load")
def load() -> dict:
    """Load the model now (otherwise the first request does it)."""
    started = time.perf_counter()
    engine.load()
    return {"loaded": True, "seconds": round(time.perf_counter() - started, 1), **engine.status()}


@app.post("/unload")
def unload() -> dict:
    """Free the GPU for another job (Ollama models, training)."""
    engine.unload()
    return {"loaded": False}


@app.post("/generate")
def generate(req: GenerateIn) -> dict:
    hits = prompt_violations(req.prompt) + prompt_violations(req.negative_prompt)
    if hits:
        raise HTTPException(status_code=422, detail=f"prompt refused: {', '.join(sorted(set(hits)))}")
    out = engine.generate(req)
    if out["flagged"]:
        # Dropped, never stored or returned.
        raise HTTPException(status_code=422, detail="image refused by the safety checker")
    return {"image_png_b64": base64.b64encode(out["png"]).decode(), "seed": out["seed"],
            "seconds": out["seconds"], "steps": req.steps, "size": req.size, "model": MODEL,
            "checks": {"prompt": "ok", "output": "ok"}}


def main() -> None:
    ap = argparse.ArgumentParser(description="AI Desk SDXL worker (127.0.0.1 only)")
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--preload", action="store_true", help="load the model before serving")
    args = ap.parse_args()
    if args.preload:
        engine.load()
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
