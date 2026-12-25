# based on https:#github.com/codalab/codabench/blob/develop/compute_worker/compute_worker.py
import logging
import os
import ssl
from typing import List

from celery import Celery
from celery.app.log import TaskFormatter
from celery.signals import after_setup_logger, worker_process_init

from ai4realnet_orchestrators.railway.orchestrator_definitions import railway_orchestrator
from ai4realnet_orchestrators.telemetry import mark_submission, setup_tracing
# NOTE: import YourTestRunner implementations here:
from fab_clientlib import ApiClient, DefaultApi, Configuration

logger = logging.getLogger(__name__)

app = Celery(
  broker=os.environ.get('BROKER_URL'),
  backend=os.environ.get('BACKEND_URL'),
  queue=os.environ.get("BENCHMARK_ID"),
  broker_use_ssl={
    'keyfile': os.environ.get("RABBITMQ_KEYFILE"),
    'certfile': os.environ.get("RABBITMQ_CERTFILE"),
    'ca_certs': os.environ.get("RABBITMQ_CA_CERTS"),
    'cert_reqs': ssl.CERT_REQUIRED
  }
)


@worker_process_init.connect(weak=False)
def init_tracing(*args, **kwargs):
  # per worker process: continues the FAB backend's trace from the task message (telemetry.py), off without OTEL_TRACES_EXPORTER
  setup_tracing("ai4realnet-orchestrator-railway")


@after_setup_logger.connect(weak=False)
def log_submission_id(logger, format, colorize, *args, **kwargs):
  # every log line of a task ends with submission_id=<id> (Celery's task id, which FAB sets to the submission's ID), so
  # Loki finds a submission's whole log (flatland-benchmarks observability/alloy/pipeline.alloy); outside a task "???"
  for handler in logger.handlers:
    handler.setFormatter(TaskFormatter(format + " submission_id=%(task_id)s", use_color=colorize))


# https:#docs.celeryq.dev/en/stable/userguide/tasks.html#bound-tasks: A task being bound means the first argument to the task will always be the task instance (self).
# https:#docs.celeryq.dev/en/stable/userguide/tasks.html#names: Every task must have a unique name.
@app.task(name="Railway", bind=True)
def orchestrator(self, submission_data_url: str, tests: List[str] = None, **kwargs):
  submission_id = self.request.id
  mark_submission(submission_id)
  benchmark_id = orchestrator.name
  logger.info(
    f"Queue/task {benchmark_id} received submission {submission_id} with submission_data_url={submission_data_url} for tests={tests}"
  )
  # fail fast
  check_fab_healthy()
  return railway_orchestrator.run(
    submission_id=submission_id,
    submission_data_url=submission_data_url,
    tests=tests,
    scenario_ids=kwargs.get("scenario_ids"),
  )


def check_fab_healthy():
  FAB_API_URL = os.environ.get("FAB_API_URL")
  fab = DefaultApi(ApiClient(configuration=Configuration(host=FAB_API_URL)))
  print(fab.health_live_get())
