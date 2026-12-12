"""Build exact-outside-word pitch controls from matched original Talker PCM."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24_000
HOP = 480
RAMP = 288


def scope_samples(stock, controlled, start, stop):
    if (stock.shape != controlled.shape or stock.ndim != 1 or stock.dtype != np.int16 or controlled.dtype != stock.dtype
            or not 0 <= start < stop <= len(stock)):
        raise ValueError("word pitch requires matched PCM16 and an in-bounds sample window")
    output = stock.copy()
    length = stop - start
    ramp = min(RAMP, length / 2)
    distance = np.arange(length, dtype=float) + .5
    taper = .5 - .5 * np.cos(np.pi * np.minimum(np.minimum(distance, length - distance) / ramp, 1.))
    original = stock[start:stop].astype(float)
    changed = controlled[start:stop].astype(float)
    # Mix in floating point so opposite-polarity PCM16 peaks cannot overflow.
    output[start:stop] = np.rint(original + (changed - original) * taper).astype(np.int16)
    return output


def read_wave(path, metadata):
    if digest(path) != metadata["waveform_sha256"]:
        raise ValueError(f"frozen PCM digest changed for {path.name}")
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()) != (RATE, 1, 2, metadata["samples"]):
            raise ValueError(f"the native sample clock changed for {path.name}")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")


def render(args):
    source = read_pinned(args.renders, args.renders_sha256)
    if not source["directive_pitch_probe"] or not all(case["native_pcm_exact"] for case in source["cases"].values()):
        raise ValueError("word scoping requires paired directive renders with verified stock PCM")
    args.out.mkdir(mode=0o700)
    result = {}
    scoped_takes = 0
    for step, (key, case) in enumerate(source["cases"].items(), 1):
        original = case["arms"]["stock"]
        reference_path = args.renders.parent / original["file"]
        stock = read_wave(reference_path, original)
        shutil.copyfile(reference_path, args.out / original["file"])
        arms = {"stock": original}
        for name, item in case["arms"].items():
            if name == "stock":
                continue
            focus = case["focus"]
            start, stop = focus["start_frame"] * HOP, focus["stop_frame"] * HOP
            controlled = read_wave(args.renders.parent / item["file"], item)
            samples = scope_samples(stock, controlled, start, stop)
            if not (np.array_equal(samples[:start], stock[:start]) and np.array_equal(samples[stop:], stock[stop:])):
                raise RuntimeError(f"explicit word pitch altered stock outside the requested samples: {key}/{name}")
            path = args.out / item["file"]
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, RATE, len(samples), "NONE", "not compressed"))
                audio.writeframes(samples.astype("<i2", copy=False).tobytes())
            arms[name] = {**item, "waveform_sha256": digest(path), "unscoped_waveform_sha256": item["waveform_sha256"],
                          "stock_exact_outside_focus": True}
            scoped_takes += 1
        result[key] = {**case, "arms": arms}
        print(f"progress {step}/{len(source['cases'])} {key}", flush=True)
    write_json(args.out / "renders.json", {**source, "cases": result, "source_sha256": digest(Path(__file__)),
                                          "scope": "Original Talker fixed-frame pitch controls confined to a raised-cosine window in emitted PCM.",
                                          "pcm_scope": {"source_renders_sha256": args.renders_sha256, "sample_rate_hz": RATE,
                                                        "taper_samples": RAMP, "exact_outside_focus": scoped_takes}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--renders", type=Path, required=True)
    cli.add_argument("--renders-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    render(cli.parse_args())
