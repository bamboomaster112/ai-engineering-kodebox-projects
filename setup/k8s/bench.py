"""Load-test OpenAI-compatible endpoints with AI Desk's own support prompts (streaming).

    uv run python setup/k8s/bench.py --target router=http://127.0.0.1:8200/v1@qwen3-1.7b \
        --target direct=http://127.0.0.1:8201/v1@qwen3-1.7b --concurrency 1 8 16

Each request is the support bot's real answer prompt: the system prompt, four help-center passages
found by keyword search (no model calls), and a golden question. Every question is asked three times
in the run, as a busy help desk would see, so a router that keeps a prompt on the replica that already
has it in KV cache has something to gain. Reports requests per second, output tokens per second,
time to first token and total latency (p50/p95) per target and concurrency.
Writes reports/live/bench-<label>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import random
import statistics
import time

import httpx

from aidesk.agents.support import ANSWER_SYSTEM
from aidesk.config import REPO_ROOT
from aidesk.rag.store import ensure_index, search_lexical


def prompts(n_questions: int, repeats: int, seed: int) -> list[list[dict]]:
    ensure_index()
    golden = [json.loads(x) for x in (REPO_ROOT / "tests/evals/golden_support.jsonl").read_text().splitlines()
              if x.strip()]
    questions = [g["question"] for g in golden if g.get("kind") in {"direct", "paraphrase", "multi"}][:n_questions]
    out = []
    for q in questions:
        hits = search_lexical(q, k=4)
        sources = "\n".join(
            f'<source id="{i}" title="{html.escape(h.title)}" section="{html.escape(h.section)}">'
            f"{html.escape(h.text)}</source>" for i, h in enumerate(hits, 1))
        out.append([{"role": "system", "content": ANSWER_SYSTEM.split("\nInternal marker")[0]},
                    {"role": "user", "content": f"<sources>\n{sources}\n</sources>\n<question>{html.escape(q)}</question>"}])
    jobs = [p for p in out for _ in range(repeats)]
    random.Random(seed).shuffle(jobs)
    return jobs


async def one(client: httpx.AsyncClient, url: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if "11434" in url:
        body["reasoning_effort"] = "none"  # Ollama: no thinking, same as vLLM's default for this prompt
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    started = time.perf_counter()
    first = None
    tokens = 0
    async with client.stream("POST", f"{url}/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content") and first is None:
                first = time.perf_counter() - started
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", 0)
    return {"ttft": first if first is not None else time.perf_counter() - started,
            "latency": time.perf_counter() - started, "tokens": tokens}


async def run(url: str, model: str, jobs: list[list[dict]], concurrency: int, max_tokens: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    errors = 0
    async with httpx.AsyncClient(timeout=300) as client:
        await one(client, url, model, jobs[0], 8)  # warm-up

        async def task(messages):
            nonlocal errors
            async with sem:
                try:
                    results.append(await one(client, url, model, messages, max_tokens))
                except (httpx.HTTPError, json.JSONDecodeError):
                    errors += 1

        started = time.perf_counter()
        await asyncio.gather(*(task(m) for m in jobs))
        wall = time.perf_counter() - started

    def pct(values, q):
        values = sorted(values)
        return round(values[min(len(values) - 1, int(q * len(values)))], 3) if values else None

    return {"concurrency": concurrency, "requests": len(results), "errors": errors, "wall_seconds": round(wall, 1),
            "requests_per_second": round(len(results) / wall, 2),
            "output_tokens_per_second": round(sum(r["tokens"] for r in results) / wall, 1),
            "ttft_p50": pct([r["ttft"] for r in results], 0.5), "ttft_p95": pct([r["ttft"] for r in results], 0.95),
            "latency_p50": pct([r["latency"] for r in results], 0.5),
            "latency_p95": pct([r["latency"] for r in results], 0.95),
            "mean_output_tokens": round(statistics.mean(r["tokens"] for r in results), 1) if results else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", action="append", required=True, help="name=base_url@model")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--questions", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--label", default="phase9")
    args = ap.parse_args()

    jobs = prompts(args.questions, args.repeats, seed=7)
    report = {"label": args.label, "requests_per_run": len(jobs), "max_tokens": args.max_tokens, "targets": {}}
    for spec in args.target:
        name, rest = spec.split("=", 1)
        url, model = rest.rsplit("@", 1)
        report["targets"][name] = {"url": url, "model": model, "runs": []}
        for c in args.concurrency:
            r = asyncio.run(run(url, model, jobs, c, args.max_tokens))
            report["targets"][name]["runs"].append(r)
            print(json.dumps({"target": name, **r}), flush=True)
    out = REPO_ROOT / "reports" / "live" / f"bench-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
