"""Replay a fitted low-band PCM correction against the pinned native audio clock."""

from argparse import ArgumentParser
from itertools import cycle
from pathlib import Path
import shutil
import wave

import numpy as np
from safetensors.numpy import load_file

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_causal_subband import SubbandCorrection
from score_e2_packet_lookahead import SAMPLE_RATE


CHUNKS = (127, 480, 3011, 40, 19, 3840, 563)


def stream_pcm(audio, weights):
    processor = SubbandCorrection(weights)
    outputs = []
    start = 0
    for count in cycle(CHUNKS):
        tail = audio[start:start + count]
        outputs.append(processor.push(tail))
        start += len(tail)
        if start == len(audio):
            break
    return np.concatenate(outputs)


def quantize(audio):
    return np.rint(audio * 32768.).clip(-32768, 32767).astype("<i2")


def write_pcm(path, samples):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


def run(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    if fit["selected_emphasis"] is None:
        raise ValueError("The pulse fit did not select an improved checkpoint")
    weight_file = args.fit / "residual.safetensors"
    if digest(weight_file) != fit["weights_sha256"]:
        raise ValueError("The fitted subband coefficients changed")
    weights = load_file(weight_file)["weights"]
    source = read_pinned(args.source / "context/summary.json", args.source_sha256)
    panel = read_pinned(args.source / "panel.json", source["panel_sha256"])
    stock = [row for row in source["rows"] if row["arm"] == "stock"]
    if not stock or len({row["script"] for row in stock}) != len(stock):
        raise ValueError("The archived replay must have one stock track per script")

    strengths = args.strengths
    if not strengths or sorted(set(strengths)) != strengths or any(not 0. < amount <= 1. for amount in strengths):
        raise ValueError("Use distinct increasing correction strengths between zero and one")
    variants = [(f"causal-subband-{round(amount * 100):d}", amount) for amount in strengths]
    if len({key for key, _ in variants}) != len(variants):
        raise ValueError("The recorded strength identifiers must be unique")

    context = args.out / "context"
    (context / "audio").mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source / "panel.json", args.out / "panel.json")
    rows, proof = [], []
    for index, original in enumerate(stock, 1):
        script = original["script"]
        path = args.source / "context" / original["file"]
        pcm = pcm16(path, original["waveform_sha256"])
        if len(pcm) != original["samples"]:
            raise ValueError("The archived native PCM sample clock changed")
        name = f"audio/{script}-stock.wav"
        shutil.copyfile(path, context / name)
        rows.append({**original, "file": name})
        zero = stream_pcm(pcm, np.zeros_like(weights))
        np.testing.assert_array_equal(zero, pcm)
        rows.append({**original, "id": f"{script}-zero", "arm": "zero", "file": name})
        audit = {"script": script, "samples": len(pcm), "zero_exact": True, "variants": []}
        for key, amount in variants:
            candidate = stream_pcm(pcm, amount * weights)
            whole = SubbandCorrection(amount * weights).push(pcm)
            np.testing.assert_allclose(whole, candidate, atol=1e-10, rtol=0.)
            clipped = int(np.count_nonzero((candidate < -1.) | (candidate > 32767. / 32768.)))
            if clipped:
                raise ValueError(f"{script} at {key} exceeded the original PCM range on {clipped} samples")
            encoded = quantize(candidate)
            np.testing.assert_array_equal(encoded, quantize(whole))
            filename = f"audio/{script}-{key}.wav"
            write_pcm(context / filename, encoded)
            rows.append({**original, "id": f"{script}-{key}", "arm": key, "file": filename,
                         "waveform_sha256": digest(context / filename)})
            audit["variants"].append({"arm": key, "chunk_equal_pcm": True, "saturated_samples": clipped})
        proof.append(audit)
        print(f"render {index}/{len(stock)} {script}", flush=True)
    write_json(context / "summary.json", {"scope": "Streaming low-frequency correction on unchanged native Talker PCM timing",
                                          "split": source["split"], "fit_sha256": args.fit_sha256,
                                          "source_render_sha256": args.source_sha256, "panel_sha256": source["panel_sha256"],
                                          "hift_excitation": source["hift_excitation"], "projection_bands": 0,
                                          "residual_arms": [{"id": key, "model": "Causal low-band PCM", "strength": amount}
                                                            for key, amount in variants],
                                          "rows": rows})
    write_json(args.out / "streaming.json", {"scope": "Irregular PCM delivery, original gain, check before loudspeaker",
                                            "chunk_sizes": CHUNKS, "rows": proof, "panel_entries": len(panel)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "fit", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("source-sha256", "fit-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--strengths", nargs="+", type=float, default=[.50, 1.])
    run(parser.parse_args())
