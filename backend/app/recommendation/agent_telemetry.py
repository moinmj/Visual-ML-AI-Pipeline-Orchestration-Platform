"""Per-run telemetry for the pipeline recommendation agent.

Collects (a) one record per LLM call and (b) latency per function, and exposes them
as two separate JSON objects: ``llm`` and ``latency``.
"""

import functools
import inspect
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional

from backend.app.recommendation.agent_audit_log import audit


_AUDIT_LLM_FIELDS = (
    "call_id", "operation", "provider", "model", "status", "finish_reason",
    "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms", "total_wall_ms",
    "tools_offered", "retried_no_tool_call", "tool_calls", "response_id", "error",
)


class AgentTelemetry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start = time.perf_counter()
        self.llm_calls: List[Dict[str, Any]] = []
        self.timeline: List[Dict[str, Any]] = []

    def record_function(self, name: str, started: float, ended: float) -> None:
        with self._lock:
            self.timeline.append(
                {
                    "function": name,
                    "start_ms": round((started - self._start) * 1000, 2),
                    "latency_ms": round((ended - started) * 1000, 2),
                }
            )

    def record_llm(self, **call: Any) -> None:
        with self._lock:
            call["call_id"] = len(self.llm_calls) + 1
            self.llm_calls.append(call)
        # One audit line per LLM call, so calls are logged even if the run later fails.
        audit("llm_call", **{k: call[k] for k in _AUDIT_LLM_FIELDS if k in call})

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            calls = [dict(c) for c in self.llm_calls]
            timeline = [dict(t) for t in self.timeline]

        functions: Dict[str, Dict[str, float]] = {}
        for entry in timeline:
            stats = functions.setdefault(
                entry["function"], {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
            )
            stats["calls"] += 1
            stats["total_ms"] = round(stats["total_ms"] + entry["latency_ms"], 2)
            stats["max_ms"] = max(stats["max_ms"], entry["latency_ms"])

        def _sum(key: str) -> int:
            return sum(int(c.get(key) or 0) for c in calls)

        return {
            "llm": {
                "call_count": len(calls),
                "total_latency_ms": round(sum(c.get("latency_ms") or 0 for c in calls), 2),
                "total_wall_ms": round(
                    sum(c.get("total_wall_ms") or c.get("latency_ms") or 0 for c in calls), 2
                ),
                "prompt_tokens": _sum("prompt_tokens"),
                "completion_tokens": _sum("completion_tokens"),
                "total_tokens": _sum("total_tokens"),
                "calls": calls,
            },
            "latency": {
                "total_ms": round((time.perf_counter() - self._start) * 1000, 2),
                "note": "functions[].total_ms is inclusive: a function's time includes the "
                "functions it calls, so entries overlap and do not add up to total_ms.",
                "functions": functions,
                "timeline": timeline,
            },
        }


_current: ContextVar[Optional[AgentTelemetry]] = ContextVar("agent_telemetry", default=None)


def current_telemetry() -> Optional[AgentTelemetry]:
    return _current.get()


@contextmanager
def telemetry_run() -> Iterator[AgentTelemetry]:
    """Start a telemetry run, or join the one already active in this context."""
    existing = _current.get()
    if existing is not None:
        yield existing
        return
    telemetry = AgentTelemetry()
    token = _current.set(telemetry)
    try:
        yield telemetry
    finally:
        _current.reset(token)


@contextmanager
def track(name: str) -> Iterator[None]:
    """Time a block of code under ``name``."""
    telemetry = _current.get()
    started = time.perf_counter()
    try:
        yield
    finally:
        if telemetry is not None:
            telemetry.record_function(name, started, time.perf_counter())


def timed(fn):
    """Record the latency of a sync or async function under its own name."""
    name = fn.__name__.lstrip("_")

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            with track(name):
                return await fn(*args, **kwargs)

        return async_wrapper

    @functools.wraps(fn)
    def sync_wrapper(*args, **kwargs):
        with track(name):
            return fn(*args, **kwargs)

    return sync_wrapper