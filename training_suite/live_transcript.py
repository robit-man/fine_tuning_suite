"""Append-only runtime transcript of what the live model heard, thought and said.

Enabled by setting PHOSPHOR_TRANSCRIPT_DIR. Each committed input is saved as a WAV
file (the model hears audio directly, so there is no recognized text), and each
model turn is written to transcript.jsonl with its raw output including thinking.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import wave
from pathlib import Path

_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)


def _root() -> Path | None:
    value = os.environ.get("PHOSPHOR_TRANSCRIPT_DIR")
    return Path(value) if value else None


def record(kind: str, **fields) -> None:
    root = _root()
    if root is None:
        return
    try:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        row = json.dumps({"t": round(time.time(), 3), "kind": kind, **fields}, ensure_ascii=False, default=str)
        with _LOCK, open(root / "transcript.jsonl", "a", encoding="utf-8") as handle:
            handle.write(row + "\n")
    except Exception:  # A transcript failure must never break a live turn.
        _LOG.exception("live transcript write failed")


def save_input(session: str, generation: int, pcm: bytes, rate: int) -> str | None:
    root = _root()
    if root is None:
        return None
    try:
        folder = root / "input"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = folder / f"{session}-{generation:04d}.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(pcm)
        return str(path)
    except Exception:
        _LOG.exception("live transcript audio write failed")
        return None


def history_tail(messages, count: int = 6) -> list[dict]:
    """The last few text messages, so repeated replies can be traced to their context."""
    tail = []
    for message in list(messages)[-count:]:
        content = message.get("content")
        if not isinstance(content, str):
            content = " ".join(part.get("text", f"[{part.get('type', 'media')}]") for part in content
                               if isinstance(part, dict)) if content else ""
        if "_projected_audio" in message:
            content = f"[retained audio, {len(message['_projected_audio'])} rows] {content}".strip()
        row = {"role": message.get("role"), "content": content[:400]}
        if message.get("tool_calls"):
            row["tool_calls"] = [call.get("function", call).get("name") for call in message["tool_calls"]]
        tail.append(row)
    return tail


def _plain(value):
    """JSON-safe copy of a chat message: private tensors (keys starting with _) and media bytes are dropped."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"[{type(value).__name__}]"


def training_round(messages, *, tools, audio_index, raw: str, finished: bool) -> None:
    """With PHOSPHOR_TRAINING_TRACE_DIR set, keep each model round exactly as packed, for later fitting."""
    value = os.environ.get("PHOSPHOR_TRAINING_TRACE_DIR")
    if not value:
        return
    try:
        root = Path(value)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        row = json.dumps({"t": round(time.time(), 3), "messages": _plain(list(messages)), "tools": _plain(tools),
                          "audio_index": audio_index, "raw": raw, "finished": finished},
                         ensure_ascii=False, default=str)
        with _LOCK, open(root / "rounds.jsonl", "a", encoding="utf-8") as handle:
            handle.write(row + "\n")
    except Exception:  # Tracing must never break a turn.
        _LOG.exception("training trace write failed")
