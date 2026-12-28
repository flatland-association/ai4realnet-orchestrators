# https://stackoverflow.com/questions/21953835/run-subprocess-and-print-output-to-logging
import logging
import re
import subprocess
from io import TextIOWrapper, BytesIO
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# How long to wait for the output of a timed-out command after `on_timeout` and the kill, see exec_with_logging.
DRAIN_SECONDS = 10
# How much of one container run's output (a submission's, a robustness evaluator's) is logged; the rest is dropped.
MAX_LOG_BYTES = 10 << 20
# The fields that Alloy reads from a log line (flatland-benchmarks observability/alloy/pipeline.alloy). In a container's
# output they become `<field>:`, so a submission can't put its lines into another submission's log or trace.
_LOG_FIELDS = re.compile(r"\b(submission_id|trace_id|span_id)=")


class CappedLineLog:
    """
    Logs lines of a container's output as `<prefix> <line>` until `max_bytes` (UTF-8) are logged, then one warning
    and nothing more. Lines are logged as they are, except that `submission_id=`, `trace_id=` and `span_id=` become
    `<field>:` (`_LOG_FIELDS`). With `max_bytes=None`, every line is logged.
    """

    def __init__(self, log: logging.Logger, prefix: str, level: int, max_bytes: Optional[int] = MAX_LOG_BYTES):
        self.log = log
        self.prefix = prefix
        self.level = level
        self.max_bytes = max_bytes
        self.logged = 0

    def __call__(self, line: str) -> None:
        if self.max_bytes is not None and self.logged > self.max_bytes:
            return
        self.logged += len(line.encode("utf-8", "replace"))
        if self.max_bytes is not None and self.logged > self.max_bytes:
            self.log.warning("%s more than %d bytes of output, the rest is not logged", self.prefix, self.max_bytes)
        else:
            self.log.log(self.level, "%s %s", self.prefix, _LOG_FIELDS.sub(r"\1:", line.rstrip("\r\n")))


# https://stackoverflow.com/questions/21953835/run-subprocess-and-print-output-to-logging
def log_subprocess_output(pipe, level=logging.DEBUG, label="", collect: bool = False,
                          max_log_bytes: Optional[int] = None) -> Optional[List[str]]:
    """
    Logs every line of `pipe` as `[from subprocess <label>] <line>` (`CappedLineLog`). With `max_log_bytes`, only that
    many bytes of lines are logged, then one warning; `collect` still returns every line, unchanged.
    """
    s = []
    log_line = CappedLineLog(logger, f"[from subprocess {label}]", level, max_log_bytes)
    for line in pipe.readlines():
        log_line(line)
        if collect:
            s.append(line)
    if collect:
        return s
    return None


def exec_with_logging(exec_args: List[str], log_level_stdout=logging.DEBUG, log_level_stderr=logging.WARN, collect: bool = False,
                      timeout: Optional[float] = None, on_timeout: Optional[Callable[[], None]] = None,
                      label: Optional[str] = None, max_log_bytes: Optional[int] = None):
    """
    Runs `exec_args` and logs its output (stdout and stderr together, at `log_level_stdout`), each line as
    `[from subprocess <label>] <line>`; `label` defaults to `exec_args`, `max_log_bytes` caps what is logged (see
    `log_subprocess_output`). With `max_log_bytes` (untrusted output, e.g. a submission's container), a failure's
    `RuntimeError` names only the exit code, not the output, which is in the log already, capped.

    With `timeout` (seconds), a command still running then is stopped, in this order: `on_timeout` (e.g. `docker kill`
    of the container the command runs), then a kill of the process, then its output so far is collected for at most
    `DRAIN_SECONDS` and logged; then `subprocess.TimeoutExpired` is raised. The order matters under `sudo`: the kill
    reaches only `sudo`, while the process it started (a `docker` client) keeps the output pipe open until what it runs
    has stopped. See `AbtractTestRunnerRailway._run_submission_container` for the call tree.
    """
    logger.debug(f"/ Start %s", exec_args)
    if label is None:
        label = str(exec_args)
    stdout = stderr = None
    try:
        print(exec_args)
        proc = subprocess.Popen(exec_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if on_timeout is not None:
                on_timeout()
            proc.kill()
            try:
                stdout, _ = proc.communicate(timeout=DRAIN_SECONDS)
            except subprocess.TimeoutExpired:
                # what the process started still holds the pipe: give up on the output rather than block
                proc.stdout.close()
                proc.wait()
                stdout = b""
            logger.warning("Timed out after %s s: %s", timeout, exec_args)
            log_subprocess_output(TextIOWrapper(BytesIO(stdout)), level=log_level_stdout, label=label,
                                  max_log_bytes=max_log_bytes)
            raise
        stdo = log_subprocess_output(TextIOWrapper(BytesIO(stdout)), level=log_level_stdout, label=label, collect=collect,
                                     max_log_bytes=max_log_bytes)
        stde = log_subprocess_output(TextIOWrapper(BytesIO(stderr)), level=log_level_stderr, label=label, collect=collect,
                                     max_log_bytes=max_log_bytes)
        logger.debug("\\ End %s", exec_args)
        if proc.returncode != 0:
            if max_log_bytes is not None:
                raise RuntimeError(f"Failed to run {exec_args} with returncode={proc.returncode}, see its output in the log.")
            raise RuntimeError(f"Failed to run {exec_args} with returncode={proc.returncode}. Stdout={stdout}. Stderr={stderr}")
        return stdo, stde
    except (OSError, subprocess.CalledProcessError) as exception:
        print("err")
        print(stderr)
        logger.error(stderr)
        raise RuntimeError(f"Failed to run {exec_args}. Stdout={stdout}. Stderr={stderr}") from exception