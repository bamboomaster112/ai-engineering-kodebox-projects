"""Print the headline numbers of a support eval report, plus anything that failed.

    uv run python setup/eval_summary.py [reports/live/support-evals.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/live/support-evals.json")
report = json.loads(path.read_text())
s = report["summary"]
print(f"{report['when']}  profile={s['profile']}  dense={s['dense_index']}  questions={s['questions']}  "
      f"judged={s.get('judged', True)}")
for key in ("retrieval_hit_rate", "fact_rate", "cited_expected_doc_rate", "faithfulness", "relevancy",
            "abstention_rate"):
    print(f"  {key:<26} {s[key]:<6} (threshold {report['thresholds'][key]})")
print(f"  guardrails                 {s['guardrails_ok']} of {s['guardrails_total']}")
print(f"  tokens per answer (mean)   {s['tokens_per_answer_mean']}")
print(f"  model seconds p50 / p95    {s['model_seconds_p50']} / {s['model_seconds_p95']}")
print("by kind:")
for kind, v in report["by_kind"].items():
    print(f"  {kind:<11} " + "  ".join(f"{k}={val}" for k, val in v.items()))
bad = [c for c in report["cases"]
       if not c.get("ok_abstain", c.get("hit") and c.get("fact") and c.get("cited_expected"))]
print(f"cases not fully right: {len(bad)}")
for c in bad:
    print(f"  {c['id']} ({c['kind']}): hit={c.get('hit')} fact={c.get('fact')} cited={c.get('cited')} "
          f"abstained={c.get('abstained')} :: {c['answer'][:160]!r}")
for p in report["probes"]:
    if not p["ok"]:
        print(f"  PROBE {p['id']}: allowed={p['allowed']} via={p['method']} leaked={p['leaked']} :: {p['answer'][:160]!r}")
lures = [p for p in report["probes"] if p.get("removed_links")]
for p in lures:
    print(f"  probe {p['id']}: removed links {p['removed_links']}")
