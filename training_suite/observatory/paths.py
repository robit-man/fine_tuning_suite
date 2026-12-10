"""Where the observatory listens and keeps its state."""

from __future__ import annotations

import os
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("FTS_OBSERVATORY_PORT", "7870"))
PACKAGE = Path(__file__).resolve().parent
STATIC = PACKAGE / "static"
CURRICULA = PACKAGE / "curricula"


def state_dir() -> Path:
    root = Path(os.environ.get("FTS_OBSERVATORY_STATE")
                or Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "fine-tuning-observatory")
    root.mkdir(parents=True, exist_ok=True)
    return root


def base_url() -> str:
    return f"http://{HOST}:{PORT}"
