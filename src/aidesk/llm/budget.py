"""Token ledger and caps. Every model call is recorded; caps are checked before a call is sent."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from aidesk.db import connect
from aidesk.llm.types import BudgetExceeded, Usage

_current_run: ContextVar[tuple[str, int] | None] = ContextVar("aidesk_run", default=None)


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


@contextmanager
def run_scope(cap: int | None = None, run_id: str | None = None):
    """Group calls under one run id so a single request cannot overspend. Yields the run id."""
    rid = run_id or uuid.uuid4().hex[:12]
    token = _current_run.set((rid, cap or 0))
    try:
        yield rid
    finally:
        try:
            _current_run.reset(token)
        except ValueError:  # exited from another context (for example a generator resumed elsewhere)
            _current_run.set(None)


def in_this_context(fn):
    """Wrap fn so it runs with the caller's run scope when handed to a thread pool."""
    import contextvars

    ctx = contextvars.copy_context()
    return lambda *a, **k: ctx.copy().run(fn, *a, **k)


def current_run() -> tuple[str | None, int]:
    value = _current_run.get()
    return (value[0], value[1]) if value else (None, 0)


class Ledger:
    """Records every call. The daily cap counts only metered providers (KodeKey), not local models."""

    def __init__(self, db_path: Path, run_cap: int, daily_cap: int, metered: set[str] | None = None):
        self.db_path = db_path
        self.run_cap = run_cap
        self.daily_cap = daily_cap
        self.metered = set(metered if metered is not None else {"kodekey"})

    def spent_today(self) -> int:
        if not self.metered:
            return 0
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT provider, COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens FROM usage "
                "WHERE day = ? AND cached = 0 GROUP BY provider",
                (today(),),
            ).fetchall()
        return sum(int(r["tokens"]) for r in rows if r["provider"] in self.metered)

    def spent_in_run(self, run_id: str) -> int:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM usage "
                "WHERE run_id = ? AND cached = 0",
                (run_id,),
            ).fetchone()
        return int(row[0])

    def check(self, estimate: int, metered: bool | str, run_id: str | None, run_cap: int) -> None:
        if isinstance(metered, str):  # older call sites passed a provider name
            metered = metered in self.metered
        cap = run_cap or self.run_cap
        if run_id and cap and self.spent_in_run(run_id) + estimate > cap:
            raise BudgetExceeded(f"this run would pass its {cap:,}-token cap")
        if metered and self.daily_cap and self.spent_today() + estimate > self.daily_cap:
            raise BudgetExceeded(
                f"today's {self.daily_cap:,}-token cap is reached; raise AIDESK_DAILY_TOKEN_CAP to continue"
            )

    def record(
        self,
        *,
        model: str,
        purpose: str,
        usage: Usage,
        cached: bool,
        latency_ms: int,
        provider: str,
        run_id: str | None,
        source_latency_ms: int | None = None,
    ) -> None:
        """source_latency_ms: for a cache hit, how long the original call took (evals use it)."""
        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO usage (ts, day, run_id, model, purpose, prompt_tokens, completion_tokens, "
                "cached, latency_ms, provider, source_latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    today(),
                    run_id,
                    model,
                    purpose,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    int(cached),
                    latency_ms,
                    provider,
                    source_latency_ms,
                ),
            )

    def run_stats(self, run_id: str) -> dict:
        """Cost of one run whether or not its calls came from the cache: every call's tokens, and
        model time as if nothing were cached (cache hits count their original call's latency)."""
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS calls, COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens, "
                "COALESCE(SUM(CASE WHEN cached = 0 THEN prompt_tokens + completion_tokens ELSE 0 END), 0) AS spent, "
                "COALESCE(SUM(cached), 0) AS cached_calls, "
                "COALESCE(SUM(CASE WHEN cached = 1 THEN COALESCE(source_latency_ms, 0) ELSE latency_ms END), 0) "
                "AS model_ms FROM usage WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return dict(row)

    def summary(self, day: str | None = None) -> dict:
        day = day or today()
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT provider, model, purpose, COUNT(*) AS calls, SUM(cached) AS cached_calls, "
                "SUM(CASE WHEN cached = 0 THEN prompt_tokens + completion_tokens ELSE 0 END) AS tokens "
                "FROM usage WHERE day = ? GROUP BY provider, model, purpose ORDER BY tokens DESC",
                (day,),
            ).fetchall()
        items = [dict(r) for r in rows]
        metered = [r for r in items if r["provider"] in self.metered]
        return {
            "day": day,
            "tokens": sum(int(r["tokens"] or 0) for r in items),
            "metered_tokens": sum(int(r["tokens"] or 0) for r in metered),
            "daily_cap": self.daily_cap,
            "by_model_and_purpose": items,
        }
