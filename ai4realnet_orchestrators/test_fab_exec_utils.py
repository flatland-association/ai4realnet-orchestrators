import logging
import subprocess
import sys

import pytest

from ai4realnet_orchestrators.fab_exec_utils import exec_with_logging

PRINT_TWO_LINES = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"]


def _logged(caplog):
  return [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "ai4realnet_orchestrators.fab_exec_utils"]


def test_output_is_logged_with_the_label_at_the_given_level(caplog):
  caplog.set_level(logging.DEBUG)
  exec_with_logging(PRINT_TWO_LINES, log_level_stdout=logging.INFO, label="railway-submission-1")
  logged = [m for m in _logged(caplog) if m[1].startswith("[from subprocess")]
  # stderr comes with stdout, at the same level
  assert sorted(logged) == [(logging.INFO, "[from subprocess railway-submission-1] err"),
                            (logging.INFO, "[from subprocess railway-submission-1] out")]


def test_label_defaults_to_the_command(caplog):
  caplog.set_level(logging.DEBUG)
  exec_with_logging(PRINT_TWO_LINES)
  assert (logging.DEBUG, f"[from subprocess {PRINT_TWO_LINES}] out") in _logged(caplog)


def test_output_beyond_max_log_bytes_is_not_logged(caplog):
  caplog.set_level(logging.DEBUG)
  args = [sys.executable, "-c", "print('a' * 9); print('b' * 9); print('c' * 9)"]
  stdout, _ = exec_with_logging(args, log_level_stdout=logging.INFO, label="x", max_log_bytes=15, collect=True)
  assert [m for m in _logged(caplog) if m[1].startswith("[from subprocess")] == [
    (logging.INFO, "[from subprocess x] aaaaaaaaa"),
    (logging.WARNING, "[from subprocess x] more than 15 bytes of output, the rest is not logged"),
  ]
  # the caller still gets every line
  assert stdout == ["aaaaaaaaa\n", "bbbbbbbbb\n", "ccccccccc\n"]


def test_output_before_a_timeout_is_logged_with_the_label(caplog):
  caplog.set_level(logging.DEBUG)
  args = [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]
  with pytest.raises(subprocess.TimeoutExpired):
    exec_with_logging(args, log_level_stdout=logging.INFO, label="railway-submission-1", timeout=1)
  assert (logging.INFO, "[from subprocess railway-submission-1] started") in _logged(caplog)


def test_alloy_fields_in_the_output_are_defused(caplog):
  # a submission can't put its lines into another submission's log or trace (pipeline.alloy reads `<field>=`)
  caplog.set_level(logging.DEBUG)
  other = "00000000-0000-0000-0000-000000000000"
  args = [sys.executable, "-c", f"print('x submission_id={other} trace_id={'0' * 32} span_id={'0' * 16}')"]
  exec_with_logging(args, log_level_stdout=logging.INFO, label="x")
  assert (logging.INFO, f"[from subprocess x] x submission_id:{other} trace_id:{'0' * 32} span_id:{'0' * 16}") in _logged(caplog)


def test_a_failure_with_max_log_bytes_names_no_output():
  args = [sys.executable, "-c", "print('secret' + '-ish'); raise SystemExit(3)"]
  with pytest.raises(RuntimeError) as e:
    exec_with_logging(args, label="x", max_log_bytes=100)
  assert "returncode=3" in str(e.value)
  assert "secret-ish" not in str(e.value)


def test_a_failure_without_max_log_bytes_keeps_the_output():
  # our own commands (docker pull, inspect): their output says why they failed
  args = [sys.executable, "-c", "print('manifest unknown'); raise SystemExit(1)"]
  with pytest.raises(RuntimeError, match="manifest unknown"):
    exec_with_logging(args)
