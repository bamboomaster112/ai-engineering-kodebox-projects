"""Live retrieval gate: keyword vs hybrid first-stage search on the golden set.

Run on the KodeBox:  uv run pytest -m live tests/evals/test_retrieval_evals.py -s
(or `uv run aidesk eval-retrieval` for the table alone). Query rewrites come from the fast model
(cached after the first run); query vectors come from the local embedding model.
"""

from __future__ import annotations

import json

import pytest

from aidesk.config import REPO_ROOT
from aidesk.rag.evaluate import evaluate, summary_table
from aidesk.rag.store import ingest

pytestmark = pytest.mark.live
MIN_RECALL = 0.85


@pytest.fixture(scope="module")
def report():
    ingest()
    rep = evaluate()
    out = REPO_ROOT / "reports" / "live" / "retrieval-evals.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print("\n" + summary_table(rep))
    for mode, data in rep["modes"].items():
        for miss in data["misses"]:
            print(f"  {mode:<8} miss {miss['id']:<26} recall@5={miss['recall@5']:.2f} top={miss['top_docs']}")
    return rep


def test_keyword_recall(report):
    assert report["modes"]["lexical"]["recall@5"] >= MIN_RECALL, report["modes"]["lexical"]["misses"]


def test_vectors_do_not_make_retrieval_worse(report):
    if "hybrid" not in report["modes"]:
        pytest.skip(f"no vectors in the index: {report['index'].get('dense_note')}")
    hybrid, lexical = report["modes"]["hybrid"], report["modes"]["lexical"]
    assert hybrid["recall@5"] >= lexical["recall@5"], (hybrid["recall@5"], lexical["recall@5"])
    assert hybrid["mrr"] >= lexical["mrr"] - 0.02, (hybrid["mrr"], lexical["mrr"])
