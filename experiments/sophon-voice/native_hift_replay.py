"""Differentiate the original HiFT decoder on recorded windows and excitation."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from fit_word_laugh_spectrum import HOP


@dataclass(frozen=True)
class DecodeWindow:
    start: int
    stop: int
    excitation: torch.Tensor
    final: bool
    # The source row and prefix to discard for each emitted part of this call.
    slices: tuple[tuple[int, int, int], ...]


def pcm16_bytes(audio):
    pcm = np.clip(audio.detach().float().cpu().numpy(), -1, 1) * 32767
    return pcm.astype("<i2").tobytes()


def preserve_phase_windows(engine, hift, mel, batches, expected):
    """Get exactly the decoder inputs used by the stock streaming schedule."""
    render = SimpleNamespace(mel_cum=None, off=0)
    recorded = []
    stock_parts = []
    # Capture the inputs after the original predictor and absolute phase tracker.
    decode = hift.decode
    for batch in batches:
        prefix = batch[0]["prefix_frames"]
        if any(win["prefix_frames"] != prefix for win in batch):
            raise ValueError("One native batch must use a single cumulative mel prefix")
        render.mel_cum = mel[..., :prefix]
        groups = {}
        for index, window in enumerate(batch):
            key = window["start_frame"], window["final"]
            groups.setdefault(key, []).append(index)

        calls = []

        def take_inputs(x, s, finalize):
            calls.append((x, s, finalize))
            return decode(x, s, finalize=finalize)

        entries = [(render, window["start_frame"], window["final"]) for window in batch]
        with torch.no_grad():
            hift.decode = take_inputs
            try:
                audio = engine.EN._hift_batch(hift, entries)
            finally:
                del hift.decode
        lengths = []
        for output, (_, start, _) in zip(audio, entries, strict=True):
            skip = max(0, render.off - start * HOP)
            emitted = engine.Render.after_wav(render, output, start)
            stock_parts.append(emitted)
            lengths.append((skip, len(emitted)))
        windows = []
        for (start, final), (x, excitation, actual_final), indices in zip(
            groups, calls, groups.values(), strict=True
        ):
            stop = start + x.shape[-1]
            if final != actual_final or not torch.equal(x, mel[..., start:stop].expand_as(x)):
                raise ValueError("Observed input differs from the pinned mel and HiFT schedule")
            slices = tuple((index, *lengths[index]) for index in indices)
            windows.append(DecodeWindow(start, stop, excitation.detach().clone(), final, slices))
        recorded.append(windows)
    stock = torch.from_numpy(np.concatenate(stock_parts))
    if pcm16_bytes(stock) != expected or stock.numel() != HOP * mel.shape[-1]:
        raise ValueError("The archived HiFT windows did not reproduce the original continuous PCM")
    return recorded, stock


def render_with_excitation(hift, mel, batches, *, recompute=False):
    """Backpropagate through HiFT with the original frozen source per window."""
    pieces = []
    for batch in batches:
        outputs = [None] * sum(len(window.slices) for window in batch)
        for window in batch:
            x = mel[..., window.start:window.stop].expand(len(window.slices), -1, -1)
            excite = window.excitation.to(mel.device)

            def decode(source_mel, excitation, final=window.final):
                return hift.decode(source_mel, excitation, finalize=final)

            output = checkpoint(decode, x, excite, use_reentrant=False) if recompute else decode(x, excite)
            for row, (index, skip, count) in enumerate(window.slices):
                if output.shape[-1] - min(skip, output.shape[-1]) != count:
                    raise ValueError("Trained HiFT changed the length of a native window")
                outputs[index] = output[row, skip:]
        pieces.extend(outputs)
    # The pinned Talker uses gain 0.5. HiFT limits decode amplitude to 0.99, so
    # the runtime's 0.6 soft-limiter threshold is unreachable on this path.
    return torch.cat(pieces) * .5
