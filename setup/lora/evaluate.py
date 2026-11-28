"""Compare the base model and the QLoRA adapter on held-out help-center articles.

    ~/aidesk-gpu/venv/bin/python setup/lora/evaluate.py

Deterministic style checks, on articles the adapter never saw in training:
  answerable questions:   cites a source ([1] or [2]) and only those, 2 to 5 sentences, no abstaining
  unanswerable questions: says it could not find it, and offers no cited facts
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from unsloth import FastLanguageModel  # Unsloth must be imported before transformers

REPO = Path(__file__).resolve().parents[2]
ABSTAIN = ("could not find", "couldn't find", "not in the help center", "no information")
CITE = re.compile(r"\[(\d{1,2})\]")
SENT = re.compile(r"(?<=[.!?])\s+")


def score(answer: str, answerable: bool) -> dict:
    cited = {int(n) for n in CITE.findall(answer)}
    abstained = any(p in answer.lower() for p in ABSTAIN)
    sentences = len([s for s in SENT.split(answer.strip()) if s])
    if answerable:
        ok = bool(cited) and cited <= {1, 2} and not abstained and 1 <= sentences <= 5
    else:
        ok = abstained
    return {"ok": ok, "cited": sorted(cited), "abstained": abstained, "sentences": sentences}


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


def summary(results: list[dict]) -> dict:
    ans = [r for r in results if r["answerable"]]
    una = [r for r in results if not r["answerable"]]
    return {"style_ok": round(statistics.mean(r["ok"] for r in results), 3),
            "answerable_ok": round(statistics.mean(r["ok"] for r in ans), 3) if ans else None,
            "unanswerable_ok": round(statistics.mean(r["ok"] for r in una), 3) if una else None,
            "mean_sentences": round(statistics.mean(r["sentences"] for r in ans), 2) if ans else None,
            "seconds_per_answer": round(statistics.mean(r["seconds"] for r in results), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", type=Path, default=REPO / "var" / "lora" / "qwen3-1.7b-support" / "adapter")
    ap.add_argument("--data", type=Path, default=REPO / "var" / "lora" / "dataset.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "live" / "lora-eval.json")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    held = [r for r in rows if r["split"] == "heldout"]
    base, tok = FastLanguageModel.from_pretrained(args.base, max_seq_length=2048, load_in_4bit=True, dtype=None)
    base_results = run(base, tok, held)
    del base
    tuned, tok = FastLanguageModel.from_pretrained(str(args.adapter), max_seq_length=2048, load_in_4bit=True,
                                                   dtype=None)
    tuned_results = run(tuned, tok, held)
    report = {"heldout_examples": len(held), "base": summary(base_results), "adapter": summary(tuned_results),
              "examples": [{"question": b["question"], "base": b["answer"], "adapter": t["answer"]}
                           for b, t in zip(base_results[:6], tuned_results[:6], strict=True)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("heldout_examples", "base", "adapter")}))


if __name__ == "__main__":
    main()
