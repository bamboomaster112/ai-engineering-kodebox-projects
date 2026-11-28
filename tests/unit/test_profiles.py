"""Provider profiles, routing and the features that depend on them (all offline)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import BaseModel

from aidesk.config import get_settings, parse_route, reset_settings
from aidesk.llm import Gateway
from aidesk.llm.budget import Ledger
from aidesk.llm.gateway import reset_gateway


class Answer(BaseModel):
    ok: bool


class RecordingProvider:
    """Records requests; returns fixed JSON and full-size (1024) embeddings like Ollama does."""

    def __init__(self, name: str):
        self.name = name
        self.requests: list[dict] = []
        self.embed_calls: list[tuple[list[str], int | None]] = []

    def complete(self, request, purpose):
        self.requests.append(request)
        return {"model": request["model"], "message": {"role": "assistant", "content": '{"ok": true}'},
                "finish_reason": "stop", "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    def stream(self, request, purpose):
        yield {"delta": "x"}

    def embed(self, texts, model, dimensions):
        self.embed_calls.append((list(texts), dimensions))
        rng = np.random.default_rng(len(texts))
        return {"vectors": rng.normal(size=(len(texts), 1024)).tolist(), "prompt_tokens": 1}


def live_gateway(monkeypatch, profile: str) -> tuple[Gateway, dict[str, RecordingProvider]]:
    monkeypatch.setenv("AIDESK_PROFILE", profile)
    monkeypatch.setenv("AIDESK_PROVIDER", "live")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    reset_settings()
    reset_gateway()
    gw = Gateway()
    fakes = {"kodekey": RecordingProvider("kodekey"), "ollama": RecordingProvider("ollama")}
    gw._providers.update(fakes)  # replace the real clients
    return gw, fakes


def test_parse_route_splits_only_known_providers():
    providers = {"kodekey": object(), "ollama": object()}
    assert str(parse_route("ollama:qwen3:8b", providers, "kodekey")) == "ollama:qwen3:8b"
    assert str(parse_route("qwen3:8b", providers, "ollama")) == "ollama:qwen3:8b"
    assert str(parse_route("claude-haiku-5-5", providers, "kodekey")) == "kodekey:claude-haiku-5-5"
    assert str(parse_route("google/gemini-3.5-flash", providers, "kodekey")) == "kodekey:google/gemini-3.5-flash"


def test_kodekey_profile_routes_chat_to_kodekey_and_vectors_to_ollama(monkeypatch):
    monkeypatch.setenv("AIDESK_PROFILE", "kodekey")
    reset_settings()
    s = get_settings()
    assert str(s.route_for("main")) == "kodekey:claude-sonnet-5-5"
    assert str(s.route_for("embed")) == "ollama:qwen3-embedding:0.6b"
    assert s.providers["kodekey"].metered and not s.providers["ollama"].metered


def test_gpu_profile_keeps_the_judge_on_kodekey(monkeypatch):
    monkeypatch.setenv("AIDESK_PROFILE", "gpu-local")
    reset_settings()
    s = get_settings()
    assert s.route_for("main").provider == "ollama"
    assert str(s.route_for("judge")) == "kodekey:claude-haiku-5-5"
    assert "ollama:qwen3:8b" in s.playground_models
    assert "kodekey:claude-haiku-5-5" in s.playground_models


def test_mixed_profile_keeps_safety_and_rewrites_on_kodekey(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "gpu-mixed")
    gw.chat([{"role": "user", "content": "check"}], role="fast", purpose="t")
    gw.chat([{"role": "user", "content": "answer"}], role="main", purpose="t")
    assert [r["model"] for r in fakes["kodekey"].requests] == ["claude-haiku-5-5"]
    assert [r["model"] for r in fakes["ollama"].requests] == ["qwen3:8b"]
    assert fakes["ollama"].requests[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in fakes["kodekey"].requests[0]


def test_llmd_profile_turns_thinking_off_with_the_chat_template_flag(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "k8s-llmd")
    fakes["llmd"] = RecordingProvider("llmd")
    gw._providers["llmd"] = fakes["llmd"]
    gw.chat([{"role": "user", "content": "answer"}], role="main", purpose="t")
    (req,) = fakes["llmd"].requests
    assert req["model"] == "aidesk-support"
    assert req["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "reasoning_effort" not in req


def test_role_override_from_environment(monkeypatch):
    monkeypatch.setenv("AIDESK_MODEL_MAIN", "ollama:qwen3:4b")
    reset_settings()
    assert str(get_settings().route_for("main")) == "ollama:qwen3:4b"


def test_unknown_profile_is_an_error(monkeypatch):
    monkeypatch.setenv("AIDESK_PROFILE", "nope")
    reset_settings()
    with pytest.raises(ValueError, match="not defined"):
        get_settings()


def test_calls_go_to_the_routed_provider(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "gpu-local")
    gw.chat([{"role": "user", "content": "hi"}], role="main", purpose="t")
    gw.chat([{"role": "user", "content": "grade"}], role="judge", purpose="t")
    assert [r["model"] for r in fakes["ollama"].requests] == ["qwen3:8b"]
    assert [r["model"] for r in fakes["kodekey"].requests] == ["claude-haiku-5-5"]


def test_no_think_roles_ask_ollama_to_answer_directly(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "gpu-local")
    gw.chat([{"role": "user", "content": "a"}], role="fast", purpose="t")
    gw.chat([{"role": "user", "content": "b"}], role="reasoning", purpose="t")
    fast, reasoning = fakes["ollama"].requests
    assert fast["reasoning_effort"] == "none"
    assert "reasoning_effort" not in reasoning


def test_structured_uses_native_json_schema_only_where_supported(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "gpu-local")
    assert gw.structured([{"role": "user", "content": "q"}], Answer, role="fast", purpose="t") == Answer(ok=True)
    assert fakes["ollama"].requests[-1]["response_format"]["type"] == "json_schema"
    assert gw.structured([{"role": "user", "content": "q"}], Answer, role="judge", purpose="t") == Answer(ok=True)
    assert "response_format" not in fakes["kodekey"].requests[-1]


def test_embeddings_are_cut_to_size_and_queries_get_the_instruction(monkeypatch):
    gw, fakes = live_gateway(monkeypatch, "kodekey")
    docs = gw.embed(["alpha", "beta"])
    query = gw.embed(["how do I rotate a token"], kind="query")
    assert docs.shape == (2, 512) and query.shape == (1, 512)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    (doc_texts, doc_dims), (query_texts, _) = fakes["ollama"].embed_calls
    assert doc_dims is None  # Ollama ignores "dimensions", so it is not sent
    assert doc_texts == ["alpha", "beta"]
    assert query_texts[0].startswith("Instruct: ") and query_texts[0].endswith("Query: how do I rotate a token")


def test_local_calls_do_not_count_against_the_daily_cap(tmp_path):
    from aidesk.llm.types import Usage

    ledger = Ledger(tmp_path / "x.db", run_cap=0, daily_cap=100, metered={"kodekey"})
    for provider in ("ollama", "ollama", "kodekey"):
        ledger.record(model="m", purpose="t", usage=Usage(30, 10), cached=False, latency_ms=5,
                      provider=provider, run_id="r1")
    assert ledger.spent_today() == 40
    ledger.check(50, False, None, 0)  # a local call is never stopped by the daily cap


def test_run_stats_counts_cached_calls_at_their_original_cost(monkeypatch):
    gw, _ = live_gateway(monkeypatch, "kodekey")
    from aidesk.llm.budget import run_scope

    msgs = [{"role": "user", "content": "same"}]
    with run_scope() as first:
        gw.chat(msgs, role="main", purpose="t")
    with run_scope() as second:
        gw.chat(msgs, role="main", purpose="t")
    a, b = gw.ledger.run_stats(first), gw.ledger.run_stats(second)
    assert a["tokens"] == b["tokens"] == 10
    assert a["spent"] == 10 and b["spent"] == 0 and b["cached_calls"] == 1
