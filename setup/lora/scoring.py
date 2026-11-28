"""Deterministic style checks shared by the LoRA evaluations (no model imports, runs anywhere).

answerable questions:   cites a source ([1] or [2]) and only those, 1 to 5 sentences, no abstaining
unanswerable questions: says it could not find it (it may still point to a related, cited fact)
"""

from __future__ import annotations

import re
import statistics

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


def summary(results: list[dict]) -> dict:
    ans = [r for r in results if r["answerable"]]
    una = [r for r in results if not r["answerable"]]
    return {"examples": len(results), "answerable": len(ans), "unanswerable": len(una),
            "style_ok": round(statistics.mean(r["ok"] for r in results), 3),
            "answerable_ok": round(statistics.mean(r["ok"] for r in ans), 3) if ans else None,
            "unanswerable_ok": round(statistics.mean(r["ok"] for r in una), 3) if una else None,
            "wrongly_abstained": sum(r["abstained"] for r in ans),
            "mean_sentences": round(statistics.mean(r["sentences"] for r in ans), 2) if ans else None,
            "seconds_per_answer": round(statistics.mean(r["seconds"] for r in results), 2)}
