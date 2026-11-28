"""OpenTelemetry tracing. Spans go to var/traces.jsonl, and to any OTLP collector you configure
(for example a local Arize Phoenix) when OTEL_EXPORTER_OTLP_ENDPOINT is set.

Model, retrieval and tool spans carry OpenInference attributes (openinference.span.kind,
llm.token_count.*, input.value, retrieval.documents.*), which Phoenix uses to show prompts,
token counts and retrieved passages. Set AIDESK_TRACE_CONTENT=0 to keep prompt and answer text
out of traces (only sizes, models and token counts are kept then).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from aidesk.config import get_settings

_configured = False
CONTENT_LIMIT = 4000


def trace_content() -> bool:
    return os.environ.get("AIDESK_TRACE_CONTENT", "1").strip() != "0"


def _clip(text: Any) -> str:
    text = text if isinstance(text, str) else json.dumps(text, default=str, ensure_ascii=False)
    return text if len(text) <= CONTENT_LIMIT else text[: CONTENT_LIMIT - 3] + "..."


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def record_llm_span(span, *, provider: str, model: str, purpose: str, request: dict, response: dict, usage,
                    cached: bool, run_id: str | None) -> None:
    """Annotate a model-call span with OpenInference LLM attributes."""
    span.set_attribute("openinference.span.kind", "LLM")
    span.set_attribute("llm.provider", provider)
    span.set_attribute("llm.system", provider)
    span.set_attribute("llm.model_name", model)
    span.set_attribute("llm.token_count.prompt", usage.prompt_tokens)
    span.set_attribute("llm.token_count.completion", usage.completion_tokens)
    span.set_attribute("llm.token_count.total", usage.prompt_tokens + usage.completion_tokens)
    params = {k: v for k, v in request.items() if k not in {"messages", "tools", "model"}}
    span.set_attribute("llm.invocation_parameters", json.dumps(params, default=str))
    span.set_attribute("aidesk.purpose", purpose)
    span.set_attribute("aidesk.cached", cached)
    if run_id:
        span.set_attribute("session.id", run_id)
    message = response.get("message", {})
    if trace_content():
        for i, m in enumerate(request.get("messages", [])[-8:]):
            span.set_attribute(f"llm.input_messages.{i}.message.role", str(m.get("role", "")))
            span.set_attribute(f"llm.input_messages.{i}.message.content", _clip(_message_text(m.get("content"))))
        span.set_attribute("llm.output_messages.0.message.role", "assistant")
        span.set_attribute("llm.output_messages.0.message.content", _clip(message.get("content") or ""))
        last_user = next((m for m in reversed(request.get("messages", [])) if m.get("role") == "user"), {})
        span.set_attribute("input.value", _clip(_message_text(last_user.get("content"))))
        span.set_attribute("output.value", _clip(message.get("content") or message.get("tool_calls") or ""))
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function", {})
        span.set_attribute(f"llm.output_messages.0.message.tool_calls.{i}.tool_call.function.name",
                           str(fn.get("name", "")))


def record_retrieval_span(span, query: str, hits: list) -> None:
    """Annotate a retrieval span with OpenInference retriever attributes."""
    span.set_attribute("openinference.span.kind", "RETRIEVER")
    if trace_content():
        span.set_attribute("input.value", _clip(query))
    for i, h in enumerate(hits):
        prefix = f"retrieval.documents.{i}.document"
        span.set_attribute(f"{prefix}.id", h.id)
        score = h.scores.get("rerank_pos") or h.scores.get("rrf") or 0.0
        span.set_attribute(f"{prefix}.score", float(score))
        if trace_content():
            span.set_attribute(f"{prefix}.content", _clip(h.text))
        span.set_attribute(f"{prefix}.metadata", json.dumps({"title": h.title, "section": h.section,
                                                              "scores": h.scores}, default=str))
_lock = threading.Lock()


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            lines.append(json.dumps({
                "name": s.name,
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                "start": s.start_time,
                "duration_ms": round(((s.end_time or s.start_time) - s.start_time) / 1e6, 1),
                "status": s.status.status_code.name,
                "attributes": dict(s.attributes or {}),
            }, default=str))
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS


def setup_tracing(service: str = "aidesk") -> None:
    global _configured
    with _lock:
        if _configured:
            return
        # Phoenix groups traces by project; OpenInference reads it from this resource attribute.
        project = os.environ.get("PHOENIX_PROJECT_NAME", "aidesk-" + get_settings().profile)
        provider = TracerProvider(resource=Resource.create({"service.name": service,
                                                            "openinference.project.name": project}))
        provider.add_span_processor(BatchSpanProcessor(JsonlSpanExporter(get_settings().data_dir / "traces.jsonl")))
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            except ImportError:
                pass
        trace.set_tracer_provider(provider)
        _configured = True


def recent_traces(limit: int = 20) -> list[dict]:
    path = get_settings().data_dir / "traces.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in lines if line.strip()]
