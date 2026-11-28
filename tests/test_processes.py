"""Predictor processes are stopped on interruption, and silent Boltz failures are errors."""

import subprocess
import sys

import pytest

from gpcr_pipeline import af3
from gpcr_pipeline.af3 import run_logged


def test_interrupt_stops_the_child_process(tmp_path, monkeypatch):
    started = {}
    real_popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started['process'] = real_popen(*args, **kwargs)
        return started['process']

    monkeypatch.setattr(af3.subprocess, 'Popen', recording_popen)
    # The child prints one line, then sleeps; the "interrupt" arrives while we read its output.
    command = [sys.executable, '-u', '-c', 'import time; print("ready"); time.sleep(600)']
    original_print = print

    def interrupting_print(*args, **kwargs):
        original_print(*args, **kwargs)
        if args and args[0] == 'ready\n':
            raise KeyboardInterrupt

    monkeypatch.setattr('builtins.print', interrupting_print)
    with pytest.raises(KeyboardInterrupt):
        run_logged(command, tmp_path / 'child.log')
    monkeypatch.undo()
    assert started['process'].poll() is not None


def test_failure_marker_is_an_error_despite_exit_status_zero(tmp_path):
    command = [sys.executable, '-c', 'print("Failed to process input.yaml. Skipping. Error: bad template.")']
    with pytest.raises(RuntimeError, match='bad template'):
        run_logged(command, tmp_path / 'boltz.log', failure_markers=('Failed to process',))
    assert 'bad template' in (tmp_path / 'boltz.log').read_text()


def test_nonzero_exit_is_an_error(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run_logged([sys.executable, '-c', 'raise SystemExit(3)'], tmp_path / 'fail.log')
