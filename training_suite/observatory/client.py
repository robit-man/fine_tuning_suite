"""Push states to the observatory from any workflow. Nothing here ever raises into the caller.

  from training_suite.observatory.client import report
  report("fit-r1", title="Adapter fit r1", kind="train", curriculum="phosphor-prism-computer-use",
         stage="train", done=step, total=steps, metrics={"loss": loss}, resources=["gpu:0"])
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

from training_suite.observatory import paths

REPO = paths.PACKAGE.parents[1]


def _call(route: str, body=None, timeout: float = 1.5):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(paths.base_url() + route, data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def call(route: str, body=None, timeout: float = 1.5):
    """The daemon's answer, or {"error": ...} when it is not reachable."""
    try:
        return _call(route, body, timeout)
    except Exception as error:  # observation must never break the observed
        return {"error": f"observatory unreachable: {error}"}


def report(workflow: str, **fields) -> dict:
    return call("/api/report", {"workflow": workflow, **fields})


def running() -> bool:
    return call("/api/health").get("ok") is True


def ensure_running(wait: float = 8.0) -> bool:
    """Start the daemon detached if it is not answering; True once it answers."""
    if running():
        return True
    log = open(paths.state_dir() / "daemon.log", "ab")
    subprocess.Popen([sys.executable, "-m", "training_suite.observatory", "serve"], cwd=REPO, stdout=log,
                     stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
                     env={**os.environ, "PYTHONPATH": str(REPO)})
    deadline = time.time() + wait
    while time.time() < deadline:
        if running():
            return True
        time.sleep(0.25)
    return False


def window_open() -> bool:
    pid_file = paths.state_dir() / "window.pid"
    try:
        pid = int(pid_file.read_text())
        os.kill(pid, 0)
        return "observatory" in open(f"/proc/{pid}/cmdline").read()
    except (OSError, ValueError):
        return False


def launch(window: bool = True) -> dict:
    """Daemon up, and the window open on this machine's display if there is one. Safe to call repeatedly."""
    up = ensure_running()
    opened = False
    if up and window and not window_open() and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        log = open(paths.state_dir() / "window.log", "ab")
        subprocess.Popen([sys.executable, "-m", "training_suite.observatory", "window"], cwd=REPO, stdout=log,
                         stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": str(REPO)})
        opened = True
    if up and window and window_open() and os.environ.get("DISPLAY") and shutil.which("wmctrl"):
        subprocess.run(["wmctrl", "-a", "Fine-tuning observatory"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"daemon": up, "url": paths.base_url(), "window": window_open() or opened}
