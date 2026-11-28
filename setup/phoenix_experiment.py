"""Record an eval report in Phoenix as an experiment, so profiles can be compared side by side.

Run it with Phoenix's own Python (it needs the phoenix client, which AI Desk itself does not):
    ~/phoenix/venv/bin/python setup/phoenix_experiment.py reports/live/support-evals-kodekey.json

The golden set is uploaded once as the dataset "aidesk-support-golden". The experiment's "task"
replays the answers already in the report, and its evaluators replay the report's scores, so this
spends no model tokens: the eval gate (tests/evals) did the real work.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from phoenix.client import Client

REPO = Path(__file__).resolve().parents[1]
DATASET = "aidesk-support-golden"


def golden() -> list[dict]:
    path = REPO / "tests" / "evals" / "golden_support.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def get_or_create_dataset(client: Client):
    try:
        return client.datasets.get_dataset(dataset=DATASET)
    except Exception:  # noqa: BLE001 - the client raises different errors for "not found" across versions
        cases = golden()
        return client.datasets.create_dataset(
            name=DATASET,
            inputs=[{"id": c["id"], "question": c["question"], "history": c.get("history", [])} for c in cases],
            outputs=[{"expect_docs": c["expect_docs"], "must_include_any": c.get("must_include_any", []),
                      "abstain": bool(c.get("abstain"))} for c in cases],
            metadata=[{"kind": c.get("kind", "direct")} for c in cases],
            dataset_description="AI Desk support bot golden questions (tests/evals/golden_support.jsonl)",
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--base-url", default=os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006"))
    args = ap.parse_args()

    report = json.loads(args.report.read_text())
    by_id = {r["id"]: r for r in report["cases"]}
    summary = report["summary"]
    client = Client(base_url=args.base_url)
    dataset = get_or_create_dataset(client)

    def task(input):  # noqa: A002 - Phoenix passes the example's input under this name
        row = by_id.get(input["id"], {})
        return {"answer": row.get("answer", ""), "cited": row.get("cited", []), "tokens": row.get("tokens"),
                "model_seconds": (row.get("model_ms") or 0) / 1000}

    def value(input, key: str) -> float:  # noqa: A002
        v = by_id.get(input["id"], {}).get(key)
        return float(v) if v is not None else 1.0  # not graded (abstention cases) counts as fine

    # Phoenix names each evaluator after its function, so each score gets its own function.
    def correct(input) -> float:  # noqa: A002
        row = by_id.get(input["id"], {})
        if "ok_abstain" in row:
            return float(row["ok_abstain"])
        return float(bool(row.get("hit") and row.get("fact") and row.get("cited_expected")))

    def faithfulness(input) -> float:  # noqa: A002
        return value(input, "faithfulness")

    def relevancy(input) -> float:  # noqa: A002
        return value(input, "relevancy")

    experiment = client.experiments.run_experiment(
        dataset=dataset,
        task=task,
        evaluators=[correct, faithfulness, relevancy],
        experiment_name=f"{summary.get('profile', 'kodekey')} {report['when'][:16]}",
        experiment_description=json.dumps({k: summary[k] for k in summary if k != "routes"}),
        experiment_metadata={"routes": summary.get("routes", {}), "when": report["when"]},
    )
    ident = experiment.get("experiment_id") if isinstance(experiment, dict) else getattr(experiment, "id", "")
    print(f"recorded experiment {ident} for profile {summary.get('profile')} on dataset {DATASET}")


if __name__ == "__main__":
    main()
