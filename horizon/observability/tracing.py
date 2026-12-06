"""
horizon/observability/tracing.py — a small wrapper around Langfuse.

The rest of Horizon only talks to `Tracer`, so:
  - tests use NoopTracer (nothing is sent anywhere),
  - a missing Langfuse key also gives NoopTracer (the app still works),
  - a Langfuse version change only touches this file.

One trace per chat turn: run_turn opens the root, each graph node is a child span,
each tool call and each LLM call is a child of its node. What goes to Langfuse is
only the MASKED text (account numbers already removed by the guardrail).

Langfuse is built on OpenTelemetry, whose "current span" lives in a context
variable. Threads don't inherit it, so code that starts threads (the two parallel
Haiku checks) must use `in_current_context` to stay inside the same trace.
"""
from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional


class _NoopObservation:
    def update(self, **kwargs: Any) -> None:
        pass


class NoopTracer:
    """Does nothing. Used in tests and when Langfuse isn't configured."""
    enabled = False

    @contextmanager
    def trace(self, name: str, *, user_id: str, session_id: str,
              tags: Optional[list] = None) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    @contextmanager
    def span(self, name: str, *, as_type: str = "span", input: Any = None) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    @contextmanager
    def generation(self, name: str, *, model: str, input: Any = None) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    def current_trace_id(self) -> Optional[str]:
        return None

    def flush(self) -> None:
        pass


class LangfuseTracer:
    """Langfuse Python SDK v3+ (tested with 5.3.0)."""
    enabled = True

    def __init__(self, client=None):
        if client is None:
            from langfuse import Langfuse
            client = Langfuse(public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                              secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                              base_url=os.getenv("LANGFUSE_BASE_URL"))
        self.client = client

    @contextmanager
    def trace(self, name: str, *, user_id: str, session_id: str, tags: Optional[list] = None):
        from langfuse import propagate_attributes
        with self.client.start_as_current_observation(name=name, as_type="chain") as root:
            with propagate_attributes(user_id=user_id, session_id=session_id, trace_name=name,
                                      tags=tags or None):
                yield root

    @contextmanager
    def span(self, name: str, *, as_type: str = "span", input: Any = None):
        with self.client.start_as_current_observation(name=name, as_type=as_type,
                                                      input=input) as obs:
            yield obs

    @contextmanager
    def generation(self, name: str, *, model: str, input: Any = None):
        with self.client.start_as_current_observation(name=name, as_type="generation",
                                                      model=model, input=input) as obs:
            yield obs

    def current_trace_id(self) -> Optional[str]:
        return self.client.get_current_trace_id()

    def flush(self) -> None:
        self.client.flush()


def make_tracer():
    """LangfuseTracer if the keys are set, otherwise NoopTracer."""
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return LangfuseTracer()
    return NoopTracer()


def in_current_context(fn: Callable) -> Callable:
    """Wrap fn so it runs inside the caller's tracing context, even in another thread."""
    ctx = contextvars.copy_context()
    return lambda *a, **kw: ctx.run(fn, *a, **kw)
