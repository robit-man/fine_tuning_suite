"""Serve Prism as usual, but during a teacher episode emit the scripted round instead of decoding.

  python teacher_serve.py sophon-native-serve --profile P ...   (same arguments as python -m training_suite)

While PHOSPHOR_TEACHER_CASE names an existing case file, each assistant round comes from teacher.next_raw; the
real server still packs the prompt, runs every tool, captures every screenshot and records the round trace, so a
demonstration has exactly the messages serving would build. Without the file, or when the teacher has no step,
the model decodes normally.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import teacher  # noqa: E402
from training_suite.cli import main  # noqa: E402
from training_suite.models import qwen4_audio_backplane as plane  # noqa: E402

_complete_turn = plane.Qwen4AudioBackplane.complete_turn
_generate = plane.Qwen4AudioBackplane.generate_token_ids


def complete_turn(self, messages, **options):
    self._teacher_messages = messages
    try:
        return _complete_turn(self, messages, **options)
    finally:
        self._teacher_messages = None


def generate_token_ids(self, packed, **options):
    case = teacher.active_case()
    messages = getattr(self, "_teacher_messages", None)
    raw = teacher.next_raw(case, messages) if case is not None and messages is not None else None
    if raw is None:
        return _generate(self, packed, **options)
    return self.tokenizer.encode(raw, add_special_tokens=False), True


plane.Qwen4AudioBackplane.complete_turn = complete_turn
plane.Qwen4AudioBackplane.generate_token_ids = generate_token_ids

if __name__ == "__main__":
    main()
