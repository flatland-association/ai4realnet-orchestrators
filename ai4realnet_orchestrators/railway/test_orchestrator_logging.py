import logging
from types import SimpleNamespace

import celery.app.log
import pytest

from ai4realnet_orchestrators.railway import orchestrator

FORMAT = "[%(levelname)s] %(message)s"


@pytest.fixture
def worker_logger():
  """A logger as Celery's worker sets it up, then passed through the `after_setup_logger` handler."""
  log = logging.getLogger("test_orchestrator_logging")
  handler = logging.StreamHandler()
  log.addHandler(handler)
  orchestrator.log_submission_id(logger=log, format=FORMAT, colorize=False)
  yield handler
  log.removeHandler(handler)


def _format(handler, message):
  return handler.format(logging.LogRecord("x", logging.INFO, __file__, 1, message, None, None))


def test_lines_of_a_task_end_with_its_submission_id(worker_logger, monkeypatch):
  # FAB sends the task with the submission's ID as Celery's task id
  task = SimpleNamespace(name="Railway", request=SimpleNamespace(id="4d40113d-0c16-4020-9835-66b3bb9b043e"))
  monkeypatch.setattr(celery.app.log, "get_current_task", lambda: task)
  assert _format(worker_logger, "[from subprocess railway-submission-1] step 3") == \
         "[INFO] [from subprocess railway-submission-1] step 3 submission_id=4d40113d-0c16-4020-9835-66b3bb9b043e"


def test_lines_outside_a_task_end_with_question_marks(worker_logger, monkeypatch):
  monkeypatch.setattr(celery.app.log, "get_current_task", lambda: None)
  assert _format(worker_logger, "worker ready") == "[INFO] worker ready submission_id=???"

