"""Show the newest desktop screenshot from a tool result to the model as an image."""

from __future__ import annotations

import json
import os
from pathlib import Path

MAX_BYTES = 16 * 1024 * 1024


def screenshot_root() -> Path:
    root = os.environ.get("PHOSPHOR_SCREENSHOT_DIR") or os.path.join(
        os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
        "phosphor-harness", "state", "screenshots",
    )
    return Path(root).resolve()


def _load(path):
    from PIL import Image

    try:
        resolved = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if (not resolved.is_relative_to(screenshot_root()) or resolved.suffix != ".png"
            or not resolved.is_file() or resolved.stat().st_size > MAX_BYTES):
        return None
    with Image.open(resolved) as image:
        return image.convert("RGB")


def screenshot_path(message):
    """Return the screenshot path named by a tool message's result, if any."""
    if message.get("role") != "tool" or not isinstance(message.get("content"), str):
        return None
    try:
        envelope = json.loads(message["content"])
    except ValueError:
        return None
    data = envelope.get("data") if isinstance(envelope, dict) else None
    shot = data.get("screenshot") if isinstance(data, dict) else None
    path = shot.get("path") if isinstance(shot, dict) else None
    return path if isinstance(path, str) else None


def attach_tool_screenshot(messages, turn_index):
    """Attach the newest screenshot after ``turn_index`` to its tool message; older ones stay text."""
    if turn_index is None:
        return messages, None
    for index in range(len(messages) - 1, turn_index, -1):
        path = screenshot_path(messages[index])
        if path is None:
            continue
        image = _load(path)
        if image is None:
            return messages, None
        attached = list(messages)
        attached[index] = {**messages[index], "content": [
            {"type": "text", "text": messages[index]["content"]}, {"type": "image", "image": image},
        ]}
        return attached, index
    return messages, None
