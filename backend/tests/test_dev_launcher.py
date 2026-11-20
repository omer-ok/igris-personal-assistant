"""Regression tests for the local development process supervisor."""

import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / "dev.py"
spec = importlib.util.spec_from_file_location("igris_dev_launcher", LAUNCHER)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_occupied_port_prevents_starting_either_service(monkeypatch, capsys):
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/available")
    monkeypatch.setattr(launcher, "port_available", lambda port: port != 8000)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("An existing listener must not cause a service to be started")

    monkeypatch.setattr(launcher.subprocess, "Popen", unexpected_launch)
    assert launcher.main() == 1
    assert "Port 8000 is already in use" in capsys.readouterr().err


def test_port_inspection_does_not_treat_lsof_errors_as_a_free_port(monkeypatch):
    result = SimpleNamespace(returncode=1, stdout="", stderr="inspection failed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="Could not inspect local ports"):
        launcher.port_available(8000)


def test_port_ownership_rejects_foreign_and_disappearing_listeners(monkeypatch):
    process = SimpleNamespace(pid=200)
    monkeypatch.setattr(launcher, "listening_pids", lambda _: {201, 202})
    monkeypatch.setattr(launcher.os, "getpgid", lambda pid: 200 if pid == 201 else 999)
    assert not launcher.port_owned_by(8000, process)

    def disappeared(_):
        raise ProcessLookupError

    monkeypatch.setattr(launcher.os, "getpgid", disappeared)
    assert not launcher.port_owned_by(8000, process)
    monkeypatch.setattr(launcher, "listening_pids", lambda _: {201})
    monkeypatch.setattr(launcher.os, "getpgid", lambda _: 200)
    assert launcher.port_owned_by(8000, process)


def test_readiness_rejects_child_exit_before_probing(monkeypatch):
    process = SimpleNamespace(poll=lambda: 1)

    def unexpected_probe(*args):
        pytest.fail("An exited process must not be considered ready")

    monkeypatch.setattr(launcher, "healthy", unexpected_probe)
    with pytest.raises(RuntimeError, match="service exited"):
        launcher.wait_ready("backend", process, 8000, "http://localhost", [process])


def test_services_share_a_token_and_terminate_if_a_child_exits(monkeypatch, capsys):
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/available")
    monkeypatch.setattr(launcher, "port_available", lambda _: True)
    monkeypatch.setattr(launcher, "wait_ready", lambda *args: None)
    monkeypatch.setattr(launcher.secrets, "token_urlsafe", lambda _: "test-token-only")
    invocations = []
    stopped = []

    class FakeProcess:
        def __init__(self, args, **kwargs):
            self.pid = 101 + len(invocations)
            invocations.append((args, kwargs))

        def poll(self):
            return 1

    monkeypatch.setattr(launcher.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(launcher, "stop_processes", lambda processes: stopped.extend(processes))

    assert launcher.main() == 1
    assert len(invocations) == len(stopped) == 2
    backend_args, backend_options = invocations[0]
    frontend_args, frontend_options = invocations[1]
    assert backend_args[:6] == ["uv", "run", "--locked", "python", "-m", "uvicorn"]
    assert frontend_args == ["npm", "run", "dev"]
    assert backend_options["start_new_session"] is True
    assert frontend_options["start_new_session"] is True
    assert backend_options["env"]["IGRIS_LOCAL_API_TOKEN"] == "test-token-only"
    assert frontend_options["env"]["IGRIS_LOCAL_API_TOKEN"] == "test-token-only"
    assert "test-token-only" not in str(capsys.readouterr())


@pytest.mark.skipif(os.name != "posix", reason="The launcher uses POSIX process groups")
def test_stop_processes_terminates_owned_process_group():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        launcher.stop_processes([process])
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
