"""
OpenTelemetry tracing for the orchestrators.

Does nothing unless `OTEL_TRACES_EXPORTER` is set: `otlp` sends spans by OTLP/HTTP to `OTEL_EXPORTER_OTLP_ENDPOINT`,
`console` prints them. Service name and resource attributes come from `OTEL_SERVICE_NAME` and
`OTEL_RESOURCE_ATTRIBUTES` (flatland-benchmarks `observability/README.md`).

The Celery worker continues the FAB backend's trace from the task message's `traceparent` header (Celery's
instrumentation, started per worker process by `setup_tracing`); `TestRunner.run` adds a span per scenario
(`scenario_span`). Submitted code gets no trace context and no SDK: it is untrusted.
"""
import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

logger = logging.getLogger(__name__)

_tracer = trace.get_tracer(__name__)
_provider = None


def setup_tracing(default_service_name: str, instrument_celery: bool = True) -> bool:
    """
    Starts the SDK if `OTEL_TRACES_EXPORTER` names an exporter; call it once per process (in a Celery worker from the
    `worker_process_init` signal, as the batch exporter's thread does not survive a fork).

    Returns whether tracing runs.
    """
    global _provider
    exporter_name = os.environ.get("OTEL_TRACES_EXPORTER", "none").strip().lower()
    if exporter_name in ("", "none") or _provider is not None:
        return _provider is not None

    from opentelemetry.sdk.resources import Resource, SERVICE_NAME
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

    if exporter_name == "console":
        processor = SimpleSpanProcessor(ConsoleSpanExporter())
    elif exporter_name == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        processor = BatchSpanProcessor(OTLPSpanExporter())
    else:
        logger.warning(f"OTEL_TRACES_EXPORTER={exporter_name} not supported (otlp, console, none): tracing stays off.")
        return False

    # OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES are read by Resource.create; the default name only fills a gap
    resource = Resource.create({SERVICE_NAME: os.environ.get("OTEL_SERVICE_NAME", default_service_name)})
    _provider = TracerProvider(resource=resource)
    _provider.add_span_processor(processor)
    trace.set_tracer_provider(_provider)

    if instrument_celery:
        from opentelemetry.instrumentation.celery import CeleryInstrumentor
        CeleryInstrumentor().instrument()
    return True


def mark_submission(submission_id: str) -> None:
    """Sets `submission_id` on the current span (the Celery task's), so its trace is found by it."""
    trace.get_current_span().set_attribute("submission_id", submission_id)


@contextmanager
def scenario_span(submission_id: Optional[str], test_id: str, scenario_id: str) -> Iterator[Span]:
    """
    A span `scenario <scenario_id>` around one scenario's run. The caller may set `outcome`; an exception marks the
    span as failed, by its type only (its message may quote the submission data URL).
    """
    attributes = {"test_id": test_id, "scenario_id": scenario_id}
    if submission_id is not None:
        attributes["submission_id"] = submission_id
    with _tracer.start_as_current_span(
            f"scenario {scenario_id}", attributes=attributes, record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as e:
            span.set_status(Status(StatusCode.ERROR, type(e).__name__))
            raise
