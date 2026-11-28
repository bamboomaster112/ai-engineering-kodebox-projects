"""Compare the base model and the QLoRA adapter on held-out help-center articles.

    ~/aidesk-gpu/venv/bin/python setup/lora/evaluate.py

Deterministic style checks, on articles the adapter never saw in training:
  answerable questions:   cites a source ([1] or [2]) and only those, 1 to 5 sentences, no abstaining
  unanswerable questions: says it could not find it
The checks live in scoring.py, shared with evaluate_ollama.py (the same test through Ollama).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from unsloth import FastLanguageModel  # Unsloth must be imported before transformers

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import score, summary  # noqa: E402  (shared with evaluate_ollama.py)


def run(model, tokenizer, rows: list[dict]) -> list[dict]:
    FastLanguageModel.for_inference(model)
    out = []
    for r in rows:
        prompt = tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        ids = model.generate(**inputs, max_new_tokens=300, do_sample=False, temperature=None, top_p=None)
        text = tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        out.append({"question": r["question"], "answerable": r["answerable"], "answer": text,
                    "seconds": round(time.perf_counter() - t0, 2), **score(text, r["answerable"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", type=Path, default=REPO / "var" / "lora" / "qwen3-1.7b-support" / "adapter")
    ap.add_argument("--data", type=Path, default=REPO / "var" / "lora" / "dataset.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "live" / "lora-eval.json")
    ap.add_argument("--skip-base", action="store_true", help="only score the adapter")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    held = [r for r in rows if r["split"] == "heldout"]
    base_results = []
    if not args.skip_base:
        base, tok = FastLanguageModel.from_pretrained(args.base, max_seq_length=2048, load_in_4bit=True, dtype=None,
        use_exact_model_name=True)
        base_results = run(base, tok, held)
        del base
    tuned, tok = FastLanguageModel.from_pretrained(str(args.adapter), max_seq_length=2048, load_in_4bit=True,
                                                   dtype=None, use_exact_model_name=True)
    tuned_results = run(tuned, tok, held)
    report = {"heldout_examples": len(held), "base": summary(base_results) if base_results else None,
              "adapter": summary(tuned_results),
              "examples": [{"question": t["question"], "answerable": t["answerable"], "adapter": t["answer"],
                            "base": base_results[i]["answer"] if base_results else None}
                           for i, t in enumerate(tuned_results[:8])]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("heldout_examples", "base", "adapter")}))


if __name__ == "__main__":
    main()
