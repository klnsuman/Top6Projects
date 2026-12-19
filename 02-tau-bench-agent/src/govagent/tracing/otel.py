"""OpenTelemetry setup: every agent step becomes a span, written to a local JSONL file (always) and to any
OTLP backend (Jaeger, Langfuse, Phoenix, Honeycomb...) when OTEL_EXPORTER_OTLP_ENDPOINT is set.

Span tree for one benchmark task:

    agent.session            task_id, domain, model, gate_mode          (one per conversation)
     └─ agent.turn           turn index, incoming message kind           (one per orchestrator call)
         ├─ agent.step       step index, stop_reason, tokens, cost, thinking summary
         │   └─ anthropic.messages.create      <- emitted by the Anthropic SDK itself, nested automatically
         ├─ governance.gate  tool, risk, checks, decision, approver
         └─ tool.observe     tool result that came back from the environment (+ round-trip latency)

Using the global TracerProvider means the SDK's own spans (with token usage, request id) nest under
ours with no extra code.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

_lock = threading.Lock()
_configured: Optional[Path] = None
SERVICE = "govagent"


class JsonlSpanExporter(SpanExporter):
    """One span per line. Small, greppable, and readable by `python -m govagent.tracing.view`."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock, open(self.path, "a") as f:
            for s in spans:
                ctx, parent = s.get_span_context(), s.parent
                f.write(json.dumps({
                    "trace_id": f"{ctx.trace_id:032x}", "span_id": f"{ctx.span_id:016x}",
                    "parent_id": f"{parent.span_id:016x}" if parent else None,
                    "name": s.name, "start_ns": s.start_time, "end_ns": s.end_time,
                    "duration_ms": round((s.end_time - s.start_time) / 1e6, 2) if s.end_time else None,
                    "status": s.status.status_code.name,
                    "attributes": dict(s.attributes or {}),
                    "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
                }, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def setup_tracing(trace_dir: str = "traces", run_name: Optional[str] = None) -> Path:
    """Idempotent: the first call in a process wins (tau2 builds one agent per task, many per process)."""
    global _configured
    with _lock:
        if _configured:
            return _configured
        run_name = run_name or os.getenv("GOVAGENT_RUN_NAME") or f"run-{os.getpid()}"
        path = Path(trace_dir) / f"{run_name}.spans.jsonl"
        provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
        _configured = path
        return path


def tracer():
    return trace.get_tracer(SERVICE)


def clip(text: str, n: int = 2000) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + f"... [+{len(text) - n} chars]"
