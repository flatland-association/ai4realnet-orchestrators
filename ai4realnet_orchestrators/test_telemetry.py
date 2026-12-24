import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from ai4realnet_orchestrators import telemetry
from ai4realnet_orchestrators.test_runner import TestRunner

_exporter = InMemorySpanExporter()
trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(_exporter))


@pytest.fixture(autouse=True)
def reset_exporter():
    _exporter.clear()


class _Runner(TestRunner):
    def run_scenario(self, scenario_id: str, submission_id: str):
        if scenario_id == "bad":
            raise ValueError("https://user:secret@example.org")
        return {"score": 1.0}


def test_span_per_scenario():
    runner = _Runner(test_id="t1", scenario_ids=["s1", "s2"])
    runner.init(submission_data_url="ghcr.io/agent", submission_id="subi")
    assert runner.run() == [("s1", "score", 1.0), ("s2", "score", 1.0)]
    spans = _exporter.get_finished_spans()
    assert [s.name for s in spans] == ["scenario s1", "scenario s2"]
    assert dict(spans[0].attributes) == {"submission_id": "subi", "test_id": "t1", "scenario_id": "s1", "outcome": "Complete"}


def test_failed_scenario_span_without_message():
    runner = _Runner(test_id="t1", scenario_ids=["bad"])
    runner.init(submission_data_url="ghcr.io/agent", submission_id="subi")
    with pytest.raises(ValueError):
        runner.run()
    (span,) = _exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "ValueError"
    assert span.events == ()
    assert "outcome" not in span.attributes


def test_setup_tracing_is_off_without_exporter(monkeypatch):
    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    assert telemetry.setup_tracing("test") is False
