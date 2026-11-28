"""Move small JSON reports between KodeBoxes through the browser terminal (no network path needed).

On the GPU box:    python3 setup/pack_reports.py pack reports/live/support-evals-gpu-mixed.json ... > /tmp/pack.txt
On the AI box:     python3 setup/pack_reports.py unpack < /tmp/pack.txt

The boxes cannot reach each other, and the GPU box cannot push to GitHub. pack trims each eval report to
what the Phoenix experiment and the docs use (no traces), gzips it and prints base64 in 150-column lines
after a SHA-256 line; unpack checks the hash and writes the files back under the same paths. Standard
library only, so it runs with the system Python.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import sys
import textwrap
from pathlib import Path

KEEP_CASE = {"id", "kind", "question", "answer", "cited", "tokens", "model_ms", "hit", "fact", "cited_expected",
             "faithfulness", "relevancy", "abstained", "ok_abstain", "retrieved", "ticket"}


def trim(report: dict) -> dict:
    if "cases" in report:
        report = {**report, "cases": [{k: v for k, v in c.items() if k in KEEP_CASE} for c in report["cases"]]}
    return report


def pack(paths: list[str]) -> None:
    files = {p: trim(json.loads(Path(p).read_text())) for p in paths}
    data = gzip.compress(json.dumps(files, separators=(",", ":")).encode(), 9)
    print(f"SHA256 {hashlib.sha256(data).hexdigest()} BYTES {len(data)}")
    print("\n".join(textwrap.wrap(base64.b64encode(data).decode(), 150)))
    print("END")


def unpack() -> None:
    lines = [x.strip() for x in sys.stdin.read().splitlines() if x.strip()]
    head = next(x for x in lines if x.startswith("SHA256 "))
    want = head.split()[1]
    body = "".join(x for x in lines[lines.index(head) + 1:] if x != "END")
    data = base64.b64decode(body)
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(f"checksum mismatch: got {got}, want {want}")
    for path, report in json.loads(gzip.decompress(data)).items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=1))
        print(f"wrote {path}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]:
        pack(sys.argv[2:])
    elif sys.argv[1:2] == ["unpack"]:
        unpack()
    else:
        raise SystemExit(__doc__)
