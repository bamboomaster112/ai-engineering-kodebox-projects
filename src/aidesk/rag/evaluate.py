"""Retrieval evaluation: how well the first stage (before reranking) finds the right articles.

For every answerable golden question it measures, per mode:
  recall@5  the share of the expected articles found in the top 5 distinct articles
  MRR       1 / rank of the first expected article (0 when it is not in the top 10)
Modes: "lexical" (keyword search of the question and its rewrites) and "hybrid" (plus vector search),
both fused with RRF. Query rewrites come from the cache after the first run, and query vectors from
the local embedding model, so a re-run costs almost nothing.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from aidesk.config import REPO_ROOT, get_settings
from aidesk.rag.retrieve import first_stage
from aidesk.rag.store import ensure_index

GOLDEN = REPO_ROOT / "tests" / "evals" / "golden_support.jsonl"


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _doc_order(hits) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen


def score_case(docs: list[str], expected: list[str], all_docs: bool) -> dict:
    top5 = docs[:5]
    if all_docs:
        recall = sum(d in top5 for d in expected) / len(expected)
    else:
        recall = 1.0 if any(d in top5 for d in expected) else 0.0
    rank = next((i + 1 for i, d in enumerate(docs[:10]) if d in expected), None)
    return {"recall@5": recall, "mrr": 1.0 / rank if rank else 0.0, "first_rank": rank}


def evaluate(modes: tuple[str, ...] = ("lexical", "hybrid"), *, expand: bool = True,
             cases: list[dict] | None = None) -> dict:
    meta = ensure_index()
    cases = [c for c in (cases or load_cases()) if c.get("expect_docs") and not c.get("abstain")]
    available = [m for m in modes if m == "lexical" or meta.get("dense")]
    per_mode: dict[str, dict] = {}
    for mode in available:
        rows = []
        for case in cases:
            # Follow-ups are scored on the full question a user would have meant.
            question = " ".join([*case.get("history", []), case["question"]])
            t0 = time.perf_counter()
            fused, queries, notes = first_stage(question, dense=(mode == "hybrid"), expand=expand)
            docs = _doc_order(fused)
            row = {"id": case["id"], "kind": case.get("kind", "direct"), "top_docs": docs[:5],
                   "ms": int((time.perf_counter() - t0) * 1000), "notes": notes,
                   **score_case(docs, case["expect_docs"], bool(case.get("all_docs")))}
            rows.append(row)
        kinds = sorted({r["kind"] for r in rows})
        per_mode[mode] = {
            "recall@5": round(statistics.mean(r["recall@5"] for r in rows), 3),
            "mrr": round(statistics.mean(r["mrr"] for r in rows), 3),
            "by_kind": {k: {"recall@5": round(statistics.mean(r["recall@5"] for r in rows if r["kind"] == k), 3),
                            "mrr": round(statistics.mean(r["mrr"] for r in rows if r["kind"] == k), 3),
                            "n": sum(r["kind"] == k for r in rows)} for k in kinds},
            "misses": [r for r in rows if r["recall@5"] < 1.0],
            "rows": rows,
        }
    settings = get_settings()
    return {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": settings.profile,
        "embed_route": str(settings.route_for("embed")) if "embed" in settings.routes else None,
        "index": {k: meta.get(k) for k in ("documents", "chunks", "dense", "dense_note", "embed_route")},
        "questions": len(cases),
        "modes": per_mode,
        "skipped_modes": [m for m in modes if m not in available],
    }


def summary_table(report: dict) -> str:
    lines = [f"{'mode':<9} {'recall@5':>9} {'MRR':>6}  by kind (recall@5)"]
    for mode, data in report["modes"].items():
        kinds = ", ".join(f"{k} {v['recall@5']:.2f}" for k, v in data["by_kind"].items())
        lines.append(f"{mode:<9} {data['recall@5']:>9.3f} {data['mrr']:>6.3f}  {kinds}")
    for mode in report.get("skipped_modes", []):
        lines.append(f"{mode:<9} skipped: the index has no vectors ({report['index'].get('dense_note')})")
    return "\n".join(lines)
