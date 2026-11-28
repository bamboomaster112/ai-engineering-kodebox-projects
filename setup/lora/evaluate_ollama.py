"""Run the LoRA held-out test through Ollama, to check the exported model serves like it trained.

    uv run python setup/lora/evaluate_ollama.py --model aidesk-support:1.7b --model qwen3:1.7b

Same held-out rows and the same deterministic checks as evaluate.py (scoring.py), but each model is
called through Ollama's OpenAI-compatible API on 127.0.0.1, greedy, with thinking off. Runs in the
project's own environment: no GPU libraries needed on the client side.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import score, summary  # noqa: E402


def run(client: OpenAI, model: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        t0 = time.perf_counter()
        resp = client.chat.completions.create(model=model, messages=r["messages"][:2], temperature=0,
                                              max_tokens=300, reasoning_effort="none")
        text = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.S).strip()
        out.append({"question": r["question"], "answerable": r["answerable"], "answer": text,
                    "seconds": round(time.perf_counter() - t0, 2), **score(text, r["answerable"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="Ollama model name; repeat to compare")
    ap.add_argument("--data", type=Path, default=REPO / "var" / "lora" / "dataset-v2.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "live" / "lora-eval-ollama.json")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    held = [r for r in rows if r["split"] == "heldout"]
    client = OpenAI(base_url=args.base_url, api_key="ollama", timeout=120)
    report = {"heldout_examples": len(held), "models": {}}
    for model in args.model:
        results = run(client, model, held)
        report["models"][model] = {"summary": summary(results),
                                   "examples": [{k: r[k] for k in ("question", "answerable", "answer", "ok")}
                                                for r in results[:8]]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({m: v["summary"] for m, v in report["models"].items()}))


if __name__ == "__main__":
    main()
