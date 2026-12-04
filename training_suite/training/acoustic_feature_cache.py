"""Reuse frozen acoustic projections with input and extractor identities."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Callable
from fcntl import LOCK_EX, flock
from pathlib import Path


class AcousticFeatureCache:
    def __init__(self, root: Path, *, extractor_sha256: str, output_width: int):
        if not re.fullmatch(r"[a-f0-9]{64}", extractor_sha256) or output_width <= 0:
            raise ValueError("feature cache requires a frozen extractor identity and output width")
        self.directory = root / extractor_sha256
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.output_width = output_width
        self.extractor_sha256 = extractor_sha256

    def _validate(self, features):
        if (
            features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != self.output_width
            or not features.is_floating_point() or not bool(features.isfinite().all())
        ):
            raise ValueError("invalid frozen acoustic feature tensor")
        return features

    def get(self, source: Path, *, audio_sha256: str, encode: Callable):
        from safetensors import safe_open
        from safetensors.torch import save_file

        with source.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != audio_sha256:
                raise ValueError("audio does not match its frozen source hash")
        file = self.directory / f"{audio_sha256}.safetensors"
        identity = {"extractor_sha256": self.extractor_sha256, "audio_sha256": audio_sha256}
        with file.with_suffix(".lock").open("a") as lock:
            flock(lock, LOCK_EX)
            if file.exists():
                with safe_open(file, framework="pt", device="cpu") as reader:
                    if reader.metadata() != identity:
                        raise ValueError("cached features have a different frozen identity")
                    return self._validate(reader.get_tensor("features"))

            features = self._validate(encode(source).detach().cpu().contiguous())
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".safetensors") as tmp:
                save_file({"features": features}, tmp.name, metadata=identity)
                os.fsync(tmp.fileno())
                # Keep the completed cache entry independent of the temporary inode name.
                os.link(tmp.name, file)
            return features
