"""Pin Hugging Face downloads to the exact commits now in the local cache.

    ~/aidesk-gpu/venv/bin/python setup/pin-image-models.py                                  # image worker
    ~/aidesk-guard/venv/bin/python setup/pin-image-models.py --pins config/guard-models.json  # safety model

Run it once after the first successful download. It rewrites the pins file with each repo's commit
hash and prints rows for MODELS.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import scan_cache_dir

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--pins", type=Path, default=REPO / "config" / "image-models.json")
PINS = ap.parse_args().pins

pins = json.loads(PINS.read_text())
cache = {repo.repo_id: repo for repo in scan_cache_dir().repos}
for repo_id in [k for k in pins if not k.startswith("_")]:
    repo = cache.get(repo_id)
    if not repo or not repo.revisions:
        print(f"{repo_id}: not downloaded, left as {pins[repo_id]}")
        continue
    newest = max(repo.revisions, key=lambda r: r.last_modified)
    pins[repo_id] = newest.commit_hash
    print(f"| {repo_id} | {newest.commit_hash[:12]} | {repo.size_on_disk / 1e9:.2f} GB |")
pins["_note"] = "Exact Hugging Face commits this repo downloads (setup/pin-image-models.py)."
PINS.write_text(json.dumps(pins, indent=2) + "\n")
