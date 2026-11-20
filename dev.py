#!/usr/bin/env python3
"""Start and supervise the local backend and frontend without storing secrets."""

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTUP_TIMEOUT = 90


class ShutdownRequested(Exception):
    def __init__(self, signum):
        self.signum = signum


def listening_pids(port):
    result = subprocess.run(
        ["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1) or result.stderr.strip():
        raise RuntimeError("Could not inspect local ports with lsof.")
    return {int(line) for line in result.stdout.splitlines() if line.isdigit()}


def port_available(port):
    return not listening_pids(port)


def port_owned_by(port, process):
    pids = listening_pids(port)
    if not pids:
        return False
    try:
        return all(os.getpgid(pid) == process.pid for pid in pids)
    except ProcessLookupError:
        return False


def healthy(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2) as response:
            return response.status == 200 and json.load(response) == {"status": "ok"}
    except (OSError, ValueError, urllib.error.URLError):
        return False


def wait_ready(name, process, port, url, processes):
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if any(child.poll() is not None for child in processes):
            raise RuntimeError(f"A service exited while waiting for {name}.")
        if port_owned_by(port, process) and healthy(url):
            return
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {name} on port {port}.")


def stop_processes(processes):
    for process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    for process in reversed(processes):
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # Allow remaining descendants the same grace period as their group leader.
    while time.monotonic() < deadline:
        alive = False
        for process in processes:
            try:
                os.killpg(process.pid, 0)
                alive = True
            except ProcessLookupError:
                pass
        if not alive:
            break
        time.sleep(0.1)
    # Also terminate any descendants left behind after their group leader exited.
    for process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def main():
    for command in ("uv", "npm", "lsof"):
        if not shutil.which(command):
            print(f"Required command not found: {command}", file=sys.stderr)
            return 1
    processes = []

    def request_shutdown(signum, _frame):
        raise ShutdownRequested(signum)

    old_handlers = {
        sig: signal.signal(sig, request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        for port in (8000, 3000):
            if not port_available(port):
                raise RuntimeError(
                    f"Port {port} is already in use. Stop its existing service first."
                )

        environment = os.environ.copy()
        environment["IGRIS_LOCAL_API_TOKEN"] = secrets.token_urlsafe(32)
        environment["IGRIS_BACKEND_URL"] = "http://localhost:8000"
        print("Starting backend...", flush=True)
        backend = subprocess.Popen(
            [
                "uv",
                "run",
                "--locked",
                "python",
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=ROOT / "backend",
            env=environment,
            start_new_session=True,
        )
        processes.append(backend)
        wait_ready("backend", backend, 8000, "http://127.0.0.1:8000/api/v1/health", processes)
        print("Starting frontend...", flush=True)
        frontend = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=ROOT / "frontend",
            env=environment,
            start_new_session=True,
        )
        processes.append(frontend)
        wait_ready("frontend", frontend, 3000, "http://localhost:3000/api/v1/health", processes)
        print(
            "Igris is ready at http://localhost:3000. Press Ctrl+C to stop both services.",
            flush=True,
        )
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        raise RuntimeError("A service exited; stopping the remaining service.")
    except ShutdownRequested as exc:
        print("\nStopping Igris...", flush=True)
        return 128 + exc.signum
    except (OSError, RuntimeError) as exc:
        print(f"Igris could not start or continue: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        stop_processes(processes)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
