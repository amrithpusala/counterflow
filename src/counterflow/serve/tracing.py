"""OpenTelemetry tracing for the API.

Spans: the FastAPI instrumentation's server span per request, then simulate.prepare,
simulate.rollout (with rollout.prime and rollout.sample inside) and simulate.summarize.

Export is configured with the standard OpenTelemetry environment variables:
- OTEL_EXPORTER_OTLP_ENDPOINT (or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT): send spans over
  OTLP/HTTP to a collector (Jaeger, Tempo, Honeycomb, Datadog agent, ...)
- OTEL_SERVICE_NAME: defaults to "counterflow"
- CF_TRACE_CONSOLE=1: also print spans to stdout (local debugging)
Without any of these, spans are recorded and dropped, which costs next to nothing.
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter


def make_provider(extra: list[SpanProcessor] | None = None) -> TracerProvider:
    name = os.environ.get("OTEL_SERVICE_NAME", "counterflow")
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: name}))
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if os.environ.get("CF_TRACE_CONSOLE") == "1":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    for p in extra or []:
        provider.add_span_processor(p)
    return provider


def instrument(app: FastAPI, provider: TracerProvider) -> None:
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider,
                                       excluded_urls="healthz")
