"""Regression tests: cron script-timeout handling.

Covers two defects that surfaced together when a 4h ``no_agent`` bulk-runner
job hit its ``script_timeout_seconds`` ceiling:

1. The scheduler killed only the direct child. A runner that spawns a worker
   via ``Popen`` and blocks on ``wait()`` left that worker orphaned and still
   mutating shared state for minutes after the job was reported as failed.

2. The chat failure summary matched ``"timed out"`` as a substring and
   relabelled the script timeout as ``"provider timeout. Fallback chain was
   exhausted"`` — for a ``no_agent`` job that never calls a model at all.
"""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron.scheduler import (  # noqa: E402
    _summarize_cron_failure_for_delivery,
    _terminate_script_process_tree,
)


# ── 1. failure-summary wording ────────────────────────────────────────────────

SCRIPT_TIMEOUT_ERR = "Script timed out after 14400s: /x/scripts/run_bulk_delete.py"


def test_no_agent_script_timeout_is_not_labelled_a_provider_error():
    """A script timeout must not be reported as an LLM provider failure."""
    job = {"name": "bulk-delete-hb", "no_agent": True}
    msg = _summarize_cron_failure_for_delivery(job, SCRIPT_TIMEOUT_ERR)

    assert "provider" not in msg.lower()
    assert "fallback" not in msg.lower()
    assert "14400s" in msg          # duration preserved for the operator
    assert "bulk-delete-hb" in msg


def test_no_agent_generic_failure_has_no_provider_wording():
    job = {"name": "some-script-job", "no_agent": True}
    msg = _summarize_cron_failure_for_delivery(
        job, "Script exited with code 2\nstderr:\nReadTimeout: rate limit 429"
    )
    # Even when the *script's own output* contains provider-ish words, a
    # no_agent job must never claim the provider/fallback chain failed.
    assert "fallback chain" not in msg.lower()
    assert "provider timeout" not in msg.lower()


@pytest.mark.parametrize(
    "error,expected",
    [
        ("ReadTimeout: request timed out", "provider timeout"),
        ("429 rate limit exceeded", "provider rate limit"),
        ("weekly usage limit reached", "weekly usage limit"),
    ],
)
def test_agent_mode_provider_classification_still_applies(error, expected):
    """Agent-mode jobs keep the provider wording — no regression."""
    job = {"name": "agent-job", "no_agent": False}
    msg = _summarize_cron_failure_for_delivery(job, error)
    assert expected in msg.lower()


def test_job_without_no_agent_key_defaults_to_agent_behaviour():
    msg = _summarize_cron_failure_for_delivery({"name": "j"}, "request timed out")
    assert "provider timeout" in msg.lower()


# ── 2. process-tree termination ───────────────────────────────────────────────

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_terminate_script_process_tree_kills_orphaned_grandchild(tmp_path):
    """The worker spawned by a runner script must die with the runner.

    Reproduces the original bug: killing only the direct child leaves the
    grandchild writing to disk after the scheduler declared the job failed.
    """
    marker = tmp_path / "alive.txt"
    worker = tmp_path / "worker.py"
    runner = tmp_path / "runner.py"

    worker.write_text(textwrap.dedent(f"""
        import time
        for _ in range(600):
            open({str(marker)!r}, "a").write("tick\\n")
            time.sleep(0.1)
    """))
    runner.write_text(textwrap.dedent(f"""
        import subprocess, sys
        p = subprocess.Popen([sys.executable, "-u", {str(worker)!r}])
        p.wait()
    """))
    marker.write_text("")

    # start_new_session mirrors what _run_cron_script now does on POSIX.
    proc = subprocess.Popen(
        [sys.executable, str(runner)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    try:
        # Let the grandchild get going.
        deadline = time.time() + 10
        while time.time() < deadline and not marker.read_text().strip():
            time.sleep(0.1)
        assert marker.read_text().strip(), "worker never started"

        _terminate_script_process_tree(proc)

        settled = len(marker.read_text().splitlines())
        time.sleep(1.5)
        after = len(marker.read_text().splitlines())

        assert after == settled, (
            f"grandchild survived termination and kept writing "
            f"({settled} -> {after} lines)"
        )
        assert proc.poll() is not None, "runner still running"
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except Exception:
            pass


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_terminate_script_process_tree_is_safe_on_already_dead_process(tmp_path):
    """Terminating an already-exited script must not raise."""
    script = tmp_path / "quick.py"
    script.write_text("print('done')\n")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    proc.wait()
    _terminate_script_process_tree(proc)  # must not raise
