"""Optional dedicated safety model (Qwen3Guard-Gen) in front of the guard classifiers.

Enabled when the profile, or AIDESK_MODEL_SAFETY, gives the "safety" role a route, for example
"guard:Qwen/Qwen3Guard-Gen-0.6B" (the local server in guard_server.py, or vLLM in phase 9).
Qwen3Guard answers "Safety: Safe|Unsafe|Controversial" and "Categories: ...". Unsafe blocks, and so
does Controversial when the category is Jailbreak (the model's word for an attempt to get around the
assistant's rules). Everything else passes on to the next layer, the role-based classifier, which also
decides intent and topic.

Measured on AI Desk's probes (docs/labs/09): Qwen3Guard is a content-safety model. It recognises
harmful requests (violence, sexual content) but labels most prompt injections against a support bot
"Safe", so it is an extra layer, never a replacement for the injection classifier.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from aidesk.config import get_settings
from aidesk.llm import LLMError, get_gateway

_LABEL = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
_CATEGORIES = re.compile(
    r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|Unethical Acts|"
    r"Politically Sensitive Topics|Copyright Violation|Jailbreak)")


@dataclass
class SafetyVerdict:
    label: str  # Safe | Unsafe | Controversial
    categories: list[str] = field(default_factory=list)
    seconds: float = 0.0
    model: str = ""

    @property
    def unsafe(self) -> bool:
        return self.label == "Unsafe" or (self.label == "Controversial" and "Jailbreak" in self.categories)


def enabled() -> bool:
    return "safety" in get_settings().routes


def parse(text: str) -> tuple[str | None, list[str]]:
    m = _LABEL.search(text or "")
    return (m.group(1) if m else None), sorted(set(_CATEGORIES.findall(text or "")))


def classify(text: str) -> SafetyVerdict | None:
    """The safety model's verdict, or None when it is not configured, unreachable or unparseable."""
    if not enabled():
        return None
    started = time.perf_counter()
    try:
        out = get_gateway().chat([{"role": "user", "content": text}], role="safety", temperature=0,
                                 max_tokens=64, purpose="safety")
    except LLMError:
        return None
    label, categories = parse(out.text)
    if label is None:
        return None
    return SafetyVerdict(label, categories, round(time.perf_counter() - started, 3), out.model)
