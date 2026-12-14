"""Wire constants and token loading for native acoustic clients and servers."""

import os
from pathlib import Path
from struct import Struct

from training_suite.models.acoustic_input import AUDIO_SAMPLE_RATE


PROTOCOL = "robit.acoustic-session.v2"
PATH = "/acoustic"
INPUT_HEADER = Struct("!I")
OUTPUT_HEADER = Struct("!QI")
INPUT_FRAME_BYTES = AUDIO_SAMPLE_RATE * 20 // 1_000 * 2
OUTPUT_SAMPLE_RATE = 24_000


def read_acoustic_token(path: Path) -> str:
    with path.open(encoding="ascii") as handle:
        if os.fstat(handle.fileno()).st_mode & 0o077:
            raise ValueError("the acoustic token file must be readable only by its owner")
        token = handle.read(257).strip()
    if not 24 <= len(token) <= 256 or not token.isascii() or not all(33 <= ord(char) <= 126 for char in token):
        raise ValueError("invalid acoustic token")
    return token
