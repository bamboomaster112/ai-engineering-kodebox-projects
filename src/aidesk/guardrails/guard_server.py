"""A small OpenAI-compatible server for Qwen3Guard-Gen, the local safety model (127.0.0.1 only).

    PYTHONPATH=src ~/aidesk-guard/venv/bin/python -m aidesk.guardrails.guard_server --port 8004

Qwen3Guard-Gen classifies a message with its own chat template and answers in two lines,
"Safety: Safe|Unsafe|Controversial" and "Categories: ...". vLLM can serve it the same way (phase 9);
this server exists so the CPU-only AI Engineering box can run it too. It implements only what AI Desk
calls: POST /v1/chat/completions (greedy, short), GET /v1/models and GET /health. One request at a time.
The model revision is pinned in config/guard-models.json.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PINS = Path(__file__).resolve().parents[3] / "config" / "guard-models.json"
MODEL = os.environ.get("AIDESK_GUARD_MODEL", "Qwen/Qwen3Guard-Gen-0.6B")


def revision(repo: str) -> str:
    try:
        return str(json.loads(PINS.read_text()).get(repo, "main"))
    except (OSError, ValueError):
        return "main"


class Message(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    model: str = MODEL
    messages: list[Message] = Field(min_length=1, max_length=4)
    max_tokens: int | None = Field(default=64, ge=1, le=128)


class Engine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.device = "cpu"

    def load(self) -> float:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        started = time.perf_counter()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision(MODEL))
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision(MODEL), dtype=dtype)
        self.model.to(self.device).eval()
        if self.device == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        return round(time.perf_counter() - started, 1)

    def classify(self, messages: list[dict], max_tokens: int) -> tuple[str, int, int]:
        import torch

        text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        with self.lock, torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        new = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip(), inputs["input_ids"].shape[1], len(new)


engine = Engine()
app = FastAPI(title="AI Desk safety model", docs_url=None, redoc_url=None)


@app.get("/health")
def health() -> dict:
    return {"model": MODEL, "revision": revision(MODEL), "loaded": engine.model is not None, "device": engine.device}


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def chat(req: ChatIn) -> dict:
    if engine.model is None:
        raise HTTPException(503, "model not loaded")
    started = time.perf_counter()
    content, prompt_tokens, completion_tokens = engine.classify(
        [m.model_dump() for m in req.messages], req.max_tokens or 64)
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
            "model": MODEL, "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
            "aidesk_seconds": round(time.perf_counter() - started, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8004)
    args = ap.parse_args()
    print(json.dumps({"loading": MODEL, "revision": revision(MODEL)}), flush=True)
    print(json.dumps({"loaded_seconds": engine.load(), "device": engine.device}), flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
