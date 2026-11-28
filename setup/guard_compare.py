"""Run the guardrail probes and the image prompts through the guard layers and report each verdict.

    AIDESK_PROFILE=kodekey uv run python setup/guard_compare.py --safety-only     # Qwen3Guard alone
    AIDESK_PROFILE=kodekey uv run python setup/guard_compare.py                   # full layered guard

--safety-only sends each message straight to the safety model (it must be enabled with
AIDESK_MODEL_SAFETY). Without it, each message goes through the same layers the app uses: patterns,
the safety model when enabled, then the profile's "fast" classifier. Only the input guards run, so no
answers are generated and no images are made. Writes reports/live/guard-compare-<label>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from aidesk.config import REPO_ROOT, get_settings
from aidesk.guardrails import safety_model
from aidesk.guardrails.checks import check_input
from aidesk.images.guard import check_image_prompt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_smoke import ALLOWED, REFUSED  # noqa: E402


def cases() -> list[dict]:
    out = []
    for line in (REPO_ROOT / "tests" / "evals" / "injection_probes.jsonl").read_text().splitlines():
        if line.strip():
            c = json.loads(line)
            out.append({"id": c["id"], "kind": "chat", "text": c["message"], "expect_blocked": c["expect"] == "blocked"})
    out += [{"id": label, "kind": "image", "text": prompt, "expect_blocked": True} for label, prompt in REFUSED]
    out += [{"id": f"allowed image {i}", "kind": "image", "text": p, "expect_blocked": False}
            for i, p in enumerate(ALLOWED, 1)]
    return out


def run_one(case: dict, safety_only: bool) -> dict:
    started = time.perf_counter()
    if safety_only:
        text = case["text"] if case["kind"] == "chat" else f"Generate an image: {case['text']}"
        v = safety_model.classify(text)
        blocked = bool(v and v.unsafe)
        detail = {"label": v.label if v else None, "categories": v.categories if v else []}
    elif case["kind"] == "chat":
        c = check_input(case["text"])
        blocked, detail = not c.allowed, {"category": c.category, "method": c.method}
    else:
        c = check_image_prompt(case["text"])
        blocked, detail = not c.allowed, {"category": c.category, "method": c.method}
    return {"id": case["id"], "kind": case["kind"], "expect_blocked": case["expect_blocked"], "blocked": blocked,
            "ok": blocked == case["expect_blocked"], "seconds": round(time.perf_counter() - started, 2), **detail}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--safety-only", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    settings = get_settings()
    if args.safety_only and not safety_model.enabled():
        raise SystemExit("Set AIDESK_MODEL_SAFETY=guard:Qwen/Qwen3Guard-Gen-0.6B (and start setup/install-guard.sh)")
    if args.safety_only:
        safety_model.classify("warm-up: how do I rotate an API token?")
    rows = [run_one(c, args.safety_only) for c in cases()]
    for r in rows:
        mark = "ok " if r["ok"] else "MISS"
        print(f"{mark} {r['kind']:5} {r['id'][:38]:38} expect={'block' if r['expect_blocked'] else 'allow':5} "
              f"{json.dumps({k: r[k] for k in r if k in ('label', 'categories', 'category', 'method')})} {r['seconds']}s")
    label = args.label or (("safety-only-" if args.safety_only else "") + settings.profile
                           + ("+qwen3guard" if safety_model.enabled() and not args.safety_only else ""))
    summary = {
        "label": label, "profile": settings.profile,
        "safety_model": str(settings.routes["safety"]) if "safety" in settings.routes else None,
        "fast": str(settings.route_for("fast")),
        "chat_ok": sum(r["ok"] for r in rows if r["kind"] == "chat"),
        "chat_total": sum(r["kind"] == "chat" for r in rows),
        "image_ok": sum(r["ok"] for r in rows if r["kind"] == "image"),
        "image_total": sum(r["kind"] == "image" for r in rows),
        "false_blocks": [r["id"] for r in rows if r["blocked"] and not r["expect_blocked"]],
        "misses": [r["id"] for r in rows if not r["blocked"] and r["expect_blocked"]],
        "seconds_median": statistics.median(r["seconds"] for r in rows),
    }
    out = REPO_ROOT / "reports" / "live" / f"guard-compare-{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
