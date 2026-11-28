"""The LLM gateway: every model call in AI Desk goes through here.

It routes each role to a provider and model (KodeKey or local Ollama, from the active profile),
applies the token caps, reuses cached answers, records usage, and hides the difference between
the real providers and the offline fake.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator
from typing import Any, TypeVar

import numpy as np
from opentelemetry import trace
from pydantic import BaseModel, ValidationError

from aidesk.config import Route, Settings, get_settings
from aidesk.llm.budget import Ledger, current_run
from aidesk.llm.cache import ResponseCache, cache_key
from aidesk.llm.fake import FakeProvider
from aidesk.llm.providers import OpenAICompatProvider, Provider
from aidesk.llm.types import ChatResult, LLMError, ToolCall, Usage
from aidesk.observability import record_llm_span

T = TypeVar("T", bound=BaseModel)
tracer = trace.get_tracer("aidesk.llm")


def _estimate_tokens(payload: Any) -> int:
    return max(1, len(json.dumps(payload, default=str)) // 4)


def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_raw": fn.get("arguments")}
        calls.append(ToolCall(id=raw.get("id", ""), name=fn.get("name", ""), arguments=args))
    return calls


MAX_RETRY_TOKENS = 8000


def _cut_off_by_thinking(response: dict[str, Any]) -> bool:
    """Cut off by max_tokens while hidden thinking used most of the budget: no text at all, or a few words
    for far more completion tokens than they could cost (about 4 characters a token)."""
    message = response.get("message", {})
    if response.get("finish_reason") != "length" or message.get("tool_calls"):
        return False
    text = (message.get("content") or "").strip()
    billed = int((response.get("usage") or {}).get("completion_tokens") or 0)
    return not text or (billed >= 64 and len(text) / 4 < 0.25 * billed)


def _cacheable(response: dict[str, Any]) -> bool:
    """Never cache a reply that was cut off or came back empty, or a re-run would replay the failure."""
    message = response.get("message", {})
    if response.get("finish_reason") == "length":
        return False
    return bool((message.get("content") or "").strip() or message.get("tool_calls"))


def extract_json(text: str) -> Any:
    """Pull the first JSON object or array out of a model reply (models sometimes add prose or fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in the model reply")


class Gateway:
    def __init__(self, settings: Settings | None = None, provider: Provider | None = None):
        self.settings = settings or get_settings()
        # A provider passed in (tests) or the fake mode serves every route.
        self._fixed: Provider | None = provider
        if provider is None and self.settings.provider == "fake":
            self._fixed = FakeProvider()
        self._providers: dict[str, Provider] = {}
        self._plock = threading.Lock()
        self.cache = ResponseCache(self.settings.db_path, self.settings.cache_enabled)
        self.ledger = Ledger(self.settings.db_path, self.settings.run_token_cap, self.settings.daily_token_cap,
                             metered={n for n in self.settings.providers if self.settings.is_metered(n)})

    @property
    def provider_name(self) -> str:
        """The default provider's name (or the fixed one in tests and fake mode)."""
        if self._fixed is not None:
            return getattr(self._fixed, "name", "custom")
        return self.settings.default_provider

    @property
    def provider(self) -> Provider:
        return self.provider_for(self.settings.default_provider)

    def provider_for(self, name: str) -> Provider:
        if self._fixed is not None:
            return self._fixed
        with self._plock:
            if name not in self._providers:
                cfg = self.settings.providers.get(name)
                if cfg is None:
                    raise LLMError(f"unknown provider {name!r}; configure it under [providers] in models.toml")
                self._providers[name] = OpenAICompatProvider(cfg.base_url, cfg.api_key, name=name,
                                                             needs_key=cfg.needs_key)
            return self._providers[name]

    def _name_for(self, route: Route) -> str:
        return getattr(self._fixed, "name", "custom") if self._fixed is not None else route.provider

    def route(self, role: str = "main", model: str | None = None) -> Route:
        """The provider and model for a call: an explicit model wins over the role's route."""
        if model:
            return self.settings.parse_model(model)
        return self.settings.route_for(role)

    def model_for(self, role: str) -> str:
        return self.settings.model_for(role)

    def _capable(self, route: Route, flag: str) -> bool:
        if self._fixed is not None:
            return False
        cfg = self.settings.providers.get(route.provider)
        return bool(cfg and getattr(cfg, flag))

    def _no_think(self, route: Route, request: dict) -> None:
        """Ask the provider to skip thinking: Ollama takes reasoning_effort, vLLM a chat-template flag."""
        if self._capable(route, "reasoning_effort_none"):
            request["reasoning_effort"] = "none"
        elif self._capable(route, "chat_template_no_think"):
            request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    def _metered(self, route: Route) -> bool:
        return self._fixed is None and self.settings.is_metered(route.provider)

    # ---- chat -----------------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str = "main",
        model: str | None = None,
        temperature: float | None = 0.2,
        top_p: float | None = None,
        max_tokens: int = 800,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        purpose: str = "chat",
        cache: bool | None = None,
        run_id: str | None = None,
    ) -> ChatResult:
        route = self.route(role, model)
        model = route.model
        pname = self._name_for(route)
        provider = self.provider_for(route.provider)
        request: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            request["temperature"] = temperature
        if top_p is not None:
            request["top_p"] = top_p
        if tools:
            request["tools"] = tools
            if tool_choice is not None:
                request["tool_choice"] = tool_choice
        if response_format:
            request["response_format"] = response_format
        if role in self.settings.no_think and not model_explicit(model, role, self):
            # Qwen3 and similar hybrid models answer directly instead of thinking first.
            self._no_think(route, request)

        scope_run, scope_cap = current_run()
        run_id = run_id or scope_run
        use_cache = self.cache.enabled if cache is None else cache
        key = cache_key(f"chat:{pname}", {**request, "purpose": purpose})

        with tracer.start_as_current_span(f"llm.{purpose}") as span:
            started = time.perf_counter()
            source_ms: int | None = None
            hit = self.cache.get(key) if use_cache else None
            if hit is not None:
                response, cached = hit, True
                usage = Usage(**response.get("usage", {}))
                source_ms = response.get("latency_ms")
            else:
                self.ledger.check(_estimate_tokens(request), self._metered(route), run_id, scope_cap)
                response, cached = provider.complete(request, purpose), False
                usage = Usage(**response.get("usage", {}))
                if _cut_off_by_thinking(response) and request["max_tokens"] < MAX_RETRY_TOKENS:
                    # Some models think before answering, and hidden thinking counts against max_tokens.
                    # A reply cut off before its text could start (or a few words in) gets one retry
                    # with a larger budget.
                    self._record(model, purpose, usage, False, started, run_id, pname)
                    request = {**request, "max_tokens": min(request["max_tokens"] * 3, MAX_RETRY_TOKENS)}
                    span.set_attribute("llm.retried_after_truncation", True)
                    started = time.perf_counter()
                    response = provider.complete(request, purpose)
                    usage = Usage(**response.get("usage", {}))
                response["latency_ms"] = int((time.perf_counter() - started) * 1000)
                if use_cache and _cacheable(response):
                    self.cache.put(key, response)
            latency_ms = int((time.perf_counter() - started) * 1000)
            self._record(model, purpose, usage, cached, started, run_id, pname, source_ms)
            record_llm_span(span, provider=pname, model=model, purpose=purpose, request=request,
                            response=response, usage=usage, cached=cached, run_id=run_id)

        message = response.get("message", {})
        return ChatResult(
            text=message.get("content") or "",
            model=response.get("model", model),
            usage=usage,
            latency_ms=latency_ms,
            cached=cached,
            tool_calls=_parse_tool_calls(message),
            finish_reason=response.get("finish_reason"),
        )

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str = "main",
        model: str | None = None,
        temperature: float | None = 0.2,
        max_tokens: int = 800,
        purpose: str = "chat",
    ) -> Iterator[str]:
        """Yield text as it arrives. Streams are never cached; usage is recorded at the end."""
        route = self.route(role, model)
        model = route.model
        pname = self._name_for(route)
        request = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            request["temperature"] = temperature
        if role in self.settings.no_think:
            self._no_think(route, request)
        run_id, cap = current_run()
        self.ledger.check(_estimate_tokens(request), self._metered(route), run_id, cap)
        started = time.perf_counter()
        usage = Usage()
        produced = []
        for event in self.provider_for(route.provider).stream(request, purpose):
            if "delta" in event:
                produced.append(event["delta"])
                yield event["delta"]
            if "usage" in event:
                usage = Usage(**event["usage"])
        if not usage.total:
            usage = Usage(_estimate_tokens(messages), _estimate_tokens("".join(produced)))
        self.ledger.record(
            model=model,
            purpose=purpose,
            usage=usage,
            cached=False,
            latency_ms=int((time.perf_counter() - started) * 1000),
            provider=pname,
            run_id=run_id,
        )

    def _record(self, model: str, purpose: str, usage: Usage, cached: bool, started: float, run_id: str | None,
                provider: str, source_latency_ms: int | None = None) -> None:
        self.ledger.record(
            model=model,
            purpose=purpose,
            usage=usage,
            cached=cached,
            latency_ms=int((time.perf_counter() - started) * 1000),
            provider=provider,
            run_id=run_id,
            source_latency_ms=source_latency_ms,
        )

    # ---- structured output -----------------------------------------------------------------

    def structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        role: str = "fast",
        purpose: str = "structured",
        max_tokens: int = 1500,
        run_id: str | None = None,
    ) -> T:
        """Ask for JSON matching a Pydantic model, validate it, and repair once if needed.

        Prompt-based JSON works on every model behind KodeKey, so it is always used. Providers that
        support native structured output (Ollama) also get response_format json_schema, which
        constrains decoding to the schema.
        """
        schema_dict = schema.model_json_schema()
        schema_json = json.dumps(schema_dict)
        response_format = None
        if self._capable(self.route(role), "json_schema"):
            response_format = {"type": "json_schema",
                               "json_schema": {"name": schema.__name__, "schema": schema_dict, "strict": True}}
        instruction = {
            "role": "system",
            "content": "Reply with one JSON object only, with no prose and no code fences. "
            f"It must validate against this JSON schema:\n{schema_json}",
        }
        convo = [instruction, *messages]
        last_error = ""
        for _attempt in range(2):
            result = self.chat(convo, role=role, temperature=0, max_tokens=max_tokens, purpose=purpose, run_id=run_id,
                               response_format=response_format)
            try:
                return schema.model_validate(extract_json(result.text))
            except (ValueError, ValidationError) as err:
                last_error = str(err)[:400]
                convo = [
                    *convo,
                    {"role": "assistant", "content": result.text},
                    {"role": "user", "content": f"That was not valid ({last_error}). Reply with the JSON object only."},
                ]
        raise LLMError(f"model did not return valid {schema.__name__} JSON: {last_error}")

    # ---- embeddings ------------------------------------------------------------------------

    def query_text(self, text: str) -> str:
        """Wrap a search query in the embed model's instruction format (documents are embedded as is)."""
        instruction = self.settings.embed_query_instruction
        if not instruction:
            return text
        return self.settings.embed_query_format.format(instruction=instruction, text=text)

    def embed(self, texts: list[str], *, purpose: str = "embed", batch_size: int = 32,
              kind: str = "document") -> np.ndarray:
        """Embed texts (cached per text), returning L2-normalised float32 vectors of the configured size.

        kind="query" adds the instruction that instruction-aware models (Qwen3-Embedding) expect.
        Providers that ignore a "dimensions" parameter return full-size vectors; those are cut to
        the configured size and normalised again, which Matryoshka-trained models support.
        """
        route = self.route("embed")
        model = route.model
        pname = self._name_for(route)
        provider = self.provider_for(route.provider)
        dims = self.settings.embed_dimensions
        send_dims = dims if (self._fixed is not None or self._capable(route, "embed_dimensions_param")) else None
        if kind == "query":
            texts = [self.query_text(t) for t in texts]
        vectors: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        keys = [cache_key(f"embed:{pname}", {"m": model, "d": dims, "t": t}) for t in texts]
        for i, key in enumerate(keys):
            hit = self.cache.get(key)
            if hit is not None:
                vectors[i] = hit
            else:
                missing.append(i)
        with tracer.start_as_current_span(f"embed.{purpose}") as span:
            span.set_attribute("openinference.span.kind", "EMBEDDING")
            span.set_attribute("embedding.model_name", model)
            span.set_attribute("aidesk.texts", len(texts))
            span.set_attribute("aidesk.cached_texts", len(texts) - len(missing))
            for start in range(0, len(missing), batch_size):
                idx = missing[start : start + batch_size]
                batch = [texts[i] for i in idx]
                run_id, cap = current_run()
                self.ledger.check(_estimate_tokens(batch), self._metered(route), run_id, cap)
                t0 = time.perf_counter()
                out = provider.embed(batch, model, send_dims)
                self.ledger.record(
                    model=model,
                    purpose=purpose,
                    usage=Usage(prompt_tokens=int(out.get("prompt_tokens", 0))),
                    cached=False,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    provider=pname,
                    run_id=run_id,
                )
                for i, vec in zip(idx, out["vectors"], strict=True):
                    vec = list(vec)[:dims]
                    vectors[i] = vec
                    self.cache.put(keys[i], vec)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def model_explicit(model: str, role: str, gw: Gateway) -> bool:
    """True when a caller picked a model other than the role's own (the playground does this)."""
    try:
        return gw.settings.route_for(role).model != model
    except KeyError:
        return True


_gateway: Gateway | None = None
_lock = threading.Lock()


def get_gateway() -> Gateway:
    global _gateway
    with _lock:
        if _gateway is None:
            _gateway = Gateway()
        return _gateway


def reset_gateway() -> None:
    global _gateway
    with _lock:
        _gateway = None
