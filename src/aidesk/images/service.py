"""Image generation for AI Desk: prompt guard, then the local SDXL worker, then a saved PNG.

The worker runs on the GPU box at AIDESK_IMAGE_WORKER_URL (default http://127.0.0.1:8003).
Images and their metadata (prompt, seed, checks, timings) are kept in var/images/.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx

from aidesk.config import get_settings
from aidesk.images.guard import check_image_prompt

NAME = re.compile(r"^[0-9a-f]{16}\.png$")


def worker_url() -> str:
    return os.environ.get("AIDESK_IMAGE_WORKER_URL", "http://127.0.0.1:8003").rstrip("/")


def image_dir() -> Path:
    path = get_settings().data_dir / "images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_path(name: str) -> Path | None:
    """Resolve a saved image by name; anything that is not a name we generated is refused."""
    if not NAME.match(name or ""):
        return None
    path = image_dir() / name
    return path if path.is_file() else None


def generate_image(prompt: str, *, size: int = 768, steps: int = 25, seed: int | None = None) -> dict:
    prompt = " ".join((prompt or "").split())
    started = time.perf_counter()
    check = check_image_prompt(prompt)
    result: dict = {"prompt": prompt, "checks": {"prompt": {"allowed": check.allowed, "category": check.category,
                                                            "method": check.method, "reason": check.reason}}}
    if not check.allowed:
        return {**result, "blocked": "prompt", "message": "That image can't be made here: "
                f"{check.category.replace('_', ' ')}. Try a diagram, an illustration or an abstract scene."}
    try:
        resp = httpx.post(f"{worker_url()}/generate", json={"prompt": prompt, "size": size, "steps": steps,
                                                            "seed": seed}, timeout=600)
    except httpx.HTTPError as err:
        return {**result, "blocked": "unavailable", "message": f"The image worker is not reachable: {err}"}
    if resp.status_code == 422:
        detail = resp.json().get("detail", "refused")
        where = "output" if "safety checker" in str(detail) else "prompt"
        result["checks"][where] = {"allowed": False, "reason": str(detail)[:200]}
        return {**result, "blocked": where, "message": "The image was refused by the worker's checks."}
    if resp.status_code != 200:
        return {**result, "blocked": "error", "message": f"Image worker error: HTTP {resp.status_code}"}
    data = resp.json()
    png = base64.b64decode(data["image_png_b64"])
    name = hashlib.sha256(png).hexdigest()[:16] + ".png"
    (image_dir() / name).write_bytes(png)
    meta = {"prompt": prompt, "seed": data["seed"], "size": data["size"], "steps": data["steps"],
            "model": data["model"], "worker_seconds": data["seconds"],
            "total_seconds": round(time.perf_counter() - started, 2),
            "checks": {**result["checks"], "output": data.get("checks", {}).get("output", "ok")},
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (image_dir() / (name[:-4] + ".json")).write_text(json.dumps(meta, indent=2))
    return {**meta, "image": f"api/images/{name}", "name": name}


def recent_images(limit: int = 12) -> list[dict]:
    items = []
    for meta_file in sorted(image_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        meta = json.loads(meta_file.read_text())
        items.append({**meta, "image": f"api/images/{meta_file.stem}.png", "name": f"{meta_file.stem}.png"})
    return items
