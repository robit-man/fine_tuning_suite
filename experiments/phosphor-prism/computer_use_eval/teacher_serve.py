"""Serve Prism as usual, but during a teacher episode emit the scripted round instead of decoding.

  python teacher_serve.py sophon-native-serve --profile P ...   (same arguments as python -m training_suite)

While PHOSPHOR_TEACHER_CASE names an existing case file, each assistant round comes from teacher.next_raw; the
real server still packs the prompt, runs every tool, captures every screenshot and records the round trace, so a
demonstration has exactly the messages serving would build. Without the file, or when the teacher has no step,
the model decodes normally.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import teacher  # noqa: E402
from training_suite.cli import main  # noqa: E402
from training_suite.models import qwen4_audio_backplane as plane  # noqa: E402

import teacher_solutions  # noqa: E402

_seen: dict[str, float] = {}


def _fresh():
    """Reload the recipes when their files change, so a fix applies to the next episode without a restart."""
    for module in (teacher_solutions, teacher):
        stamp = Path(module.__file__).stat().st_mtime
        if _seen.setdefault(module.__name__, stamp) != stamp:
            importlib.reload(module)
            _seen[module.__name__] = stamp
    return teacher


_complete_turn = plane.Qwen4AudioBackplane.complete_turn
_generate = plane.Qwen4AudioBackplane.generate_token_ids


def complete_turn(self, messages, **options):
    self._teacher_messages = messages
    try:
        return _complete_turn(self, messages, **options)
    finally:
        self._teacher_messages = None


def generate_token_ids(self, packed, **options):
    current = _fresh()
    case = current.active_case()
    messages = getattr(self, "_teacher_messages", None)
    raw = current.next_raw(case, messages) if case is not None and messages is not None else None
    if raw is None:
        return _generate(self, packed, **options)
    return self.tokenizer.encode(raw, add_special_tokens=False), True


plane.Qwen4AudioBackplane.complete_turn = complete_turn
plane.Qwen4AudioBackplane.generate_token_ids = generate_token_ids

if __name__ == "__main__":
    main()
