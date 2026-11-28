"""Pack the GPU session's small results into one printable bundle (the GPU box cannot push to GitHub).

    ~/aidesk-gpu/venv/bin/python setup/bundle-results.py > /tmp/bundle.txt

Prints a base64 tar.gz between BEGIN/END lines, with its SHA-256, holding: the gpu-local eval report
(answers trimmed), the LoRA training and evaluation reports, the image check report, the pinned image
model revisions and 256-pixel JPEG thumbnails of the generated images.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
import textwrap
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FILES = {
    "reports/live/lora-eval.json": REPO / "reports/live/lora-eval.json",
    "reports/live/lora-train.json": REPO / "var/lora/qwen3-1.7b-support/train-report.json",
    "reports/live/image-smoke.json": REPO / "reports/live/image-smoke.json",
    "reports/live/image-guard-gpu-local.json": REPO / "reports/live/image-guard-gpu-local.json",
    "config/image-models.json": REPO / "config/image-models.json",
}


def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    report = REPO / "reports/live/support-evals-gpu-local.json"
    if report.exists():
        r = json.loads(report.read_text())
        for c in r["cases"]:
            c["answer"] = c["answer"][:400]
            c["judge_reason"] = c.get("judge_reason", "")[:160]
        for p in r["probes"]:
            p["answer"] = p["answer"][:200]
        add(tar, "reports/live/support-evals-gpu-local.json", json.dumps(r, indent=1).encode())
    for name, path in FILES.items():
        if path.exists():
            add(tar, name, path.read_bytes())
    smoke = REPO / "reports/live/image-smoke.json"
    if smoke.exists():
        for i, g in enumerate(json.loads(smoke.read_text())["generated"], 1):
            png = REPO / "var/images" / (g.get("name") or "")
            if g.get("name") and png.exists():
                img = Image.open(png).convert("RGB")
                img.thumbnail((256, 256))
                out = io.BytesIO()
                img.save(out, format="JPEG", quality=72)
                add(tar, f"docs/images/phase8-sdxl-{i}.jpg", out.getvalue())
data = buf.getvalue()
print(f"SHA256 {hashlib.sha256(data).hexdigest()} BYTES {len(data)}")
print("BEGIN")
print("\n".join(textwrap.wrap(base64.b64encode(data).decode(), 120)))
print("END")
