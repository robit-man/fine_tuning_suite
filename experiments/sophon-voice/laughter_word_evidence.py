"""Frozen English CTC evidence on past audio at each speech-return decision."""

import json
import os
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned


RATE = 16000
CONTEXT = 640 * RATE // 1000
BATCH_SIZE = 12


def trailing_windows(samples, ticks):
    """Use fixed-length input with zero padding only before the recording."""
    positions = ticks[:, None] + np.arange(-CONTEXT, 0)
    return np.where(positions >= 0, samples[np.maximum(positions, 0)], 0).astype(
        np.float32
    )


class WordEvidence:
    def __init__(self, spec):
        import torch
        from transformers import AutoModelForCTC, Wav2Vec2FeatureExtractor

        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("English word evidence requires an explicit CPU scope")
        directory = Path(spec["model_directory"])
        manifest = read_pinned(Path(spec["manifest"]), spec["sha256"])
        for item in manifest["files"]:
            path = directory / item["path"]
            if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
                raise ValueError(f"Changed CTC evidence asset {path}")
        vocab = json.loads((directory / "vocab.json").read_bytes())
        self.letters = [vocab[letter] for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            directory, local_files_only=True
        )
        if self.extractor.sampling_rate != RATE:
            raise ValueError("Unexpected CTC sampling rate")
        self.model = AutoModelForCTC.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval()
        self.torch = torch
        self.reset = spec.get("reset_at_word_end", False)

    def __call__(self, samples, ticks, boundary):
        if self.reset:
            # Use the supplied previous word end, rather than the unknown return time.
            samples = samples[boundary:]
            ticks = ticks - boundary
        results = []
        for offset in range(0, len(ticks), BATCH_SIZE):
            windows = trailing_windows(samples, ticks[offset : offset + BATCH_SIZE])
            batch = self.extractor(windows, sampling_rate=RATE, return_tensors="pt")
            with self.torch.inference_mode():
                probabilities = self.model(**batch).logits.softmax(-1).numpy()
            # A state is available only at the window's final sample. Summarize
            # the most recent six CTC emissions on that same 20 ms time base.
            lexical = probabilities[:, -6:, self.letters]
            mass = lexical.sum(-1)
            tail = [
                mass,
                lexical[:, -2:].max(1),
                lexical.max(1),
                (lexical > 0.5).any(1).sum(1, keepdims=True),
            ]
            results.append(np.column_stack(tail))
        return np.concatenate(results)
