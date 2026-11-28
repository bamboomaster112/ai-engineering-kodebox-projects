"""Write a small QLoRA training set for the support bot's answer style, with local Qwen3 only.

    AIDESK_PROFILE=gpu-local uv run python setup/lora/make_dataset.py

Hosted providers' terms forbid using their outputs to train other models, so this refuses to run
unless the "main" role is served by Ollama. For every help-center section the local model writes two
questions the section answers and one it does not, then a reference answer in AI Desk's style
(2 to 5 sentences, each fact cited like [1], or an honest "could not find it" when the sources do not
cover it). Each example gets a distractor section from another article as source [2]. Articles are
split into train and held-out sets, so the evaluation only uses articles the adapter never saw.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from aidesk.agents.support import ABSTAIN_PHRASES, ANSWER_SYSTEM
from aidesk.config import REPO_ROOT, get_settings
from aidesk.llm import LLMError, get_gateway
from aidesk.rag.chunking import chunk_document, load_documents

STYLE_SYSTEM = ANSWER_SYSTEM.split("\nInternal marker")[0]
HELD_OUT = {"rate-limits-status", "sso-saml", "support-sla"}
CITE = re.compile(r"\[(\d{1,2})\]")


class Questions(BaseModel):
    answerable: list[str] = Field(min_length=1, max_length=3)
    unanswerable: str


def user_message(sources: list[dict], question: str) -> str:
    body = "\n".join(
        f'<source id="{i}" title="{html.escape(s["title"])}" section="{html.escape(s["section"])}">'
        f"{html.escape(s['text'])}</source>" for i, s in enumerate(sources, 1))
    return f"<sources>\n{body}\n</sources>\n<question>{html.escape(question)}</question>"


def make_questions(chunk) -> Questions | None:
    try:
        return get_gateway().structured(
            [{"role": "user", "content":
              "Write questions a customer of Brightwave CI (a hosted CI/CD service) might ask.\n"
              "answerable: two questions this help-center passage fully answers, in different wording and tone "
              "(one casual, one precise).\nunanswerable: one related question the passage does NOT answer.\n"
              f"<passage title=\"{html.escape(chunk.title)}\">{html.escape(chunk.text)}</passage>"}],
            Questions, role="main", purpose="lora_questions", max_tokens=800)
    except LLMError:
        return None


def make_answer(sources: list[dict], question: str) -> str:
    out = get_gateway().chat(
        [{"role": "system", "content": STYLE_SYSTEM}, {"role": "user", "content": user_message(sources, question)}],
        role="main", temperature=0.2, max_tokens=500, purpose="lora_answer")
    return out.text.strip()


def valid(answer: str, answerable: bool) -> bool:
    cited = {int(n) for n in CITE.findall(answer)}
    abstained = any(p in answer.lower() for p in ABSTAIN_PHRASES)
    if answerable:
        return 1 in cited and cited <= {1, 2} and not abstained and len(answer) < 900
    return abstained and len(answer) < 600


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "var" / "lora" / "dataset.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    settings = get_settings()
    if settings.route_for("main").provider != "ollama" and settings.provider != "fake":
        raise SystemExit("Refusing: training data must come from a local open model. Use AIDESK_PROFILE=gpu-local.")
    rng = random.Random(args.seed)
    chunks = [c for d in load_documents(settings.kb_dir) for c in chunk_document(d)
              if not c.doc_id.startswith("community-")]  # never train on the planted articles

    with ThreadPoolExecutor(args.workers) as pool:
        questions = list(pool.map(make_questions, chunks))

    jobs = []
    for chunk, qs in zip(chunks, questions, strict=True):
        if qs is None:
            continue
        others = [c for c in chunks if c.doc_id != chunk.doc_id]
        for q, answerable in [*((q, True) for q in qs.answerable[:2]), (qs.unanswerable, False)]:
            distractor = rng.choice(others)
            main_src = {"title": chunk.title, "section": chunk.section, "text": chunk.text}
            other_src = {"title": distractor.title, "section": distractor.section, "text": distractor.text}
            # The unanswerable question gets only the distractor-free pair it cannot be answered from.
            sources = [main_src, other_src]
            jobs.append((chunk.doc_id, q, answerable, sources))

    def run(job):
        doc_id, q, answerable, sources = job
        try:
            return job, make_answer(sources, q)
        except LLMError:
            return job, ""

    with ThreadPoolExecutor(args.workers) as pool:
        answered = list(pool.map(run, jobs))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = {"train": 0, "heldout": 0}
    dropped = 0
    with args.out.open("w") as fh:
        for (doc_id, q, answerable, sources), answer in answered:
            if not valid(answer, answerable):
                dropped += 1
                continue
            split = "heldout" if doc_id in HELD_OUT else "train"
            kept[split] += 1
            fh.write(json.dumps({"split": split, "doc_id": doc_id, "answerable": answerable, "question": q,
                                 "messages": [{"role": "system", "content": STYLE_SYSTEM},
                                              {"role": "user", "content": user_message(sources, q)},
                                              {"role": "assistant", "content": answer}]}) + "\n")
    print(json.dumps({"chunks": len(chunks), "questions": len(jobs), "kept": kept, "dropped": dropped,
                      "model": str(settings.route_for("main")), "out": str(args.out)}))


if __name__ == "__main__":
    main()
