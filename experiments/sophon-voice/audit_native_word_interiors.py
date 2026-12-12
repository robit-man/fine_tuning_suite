"""Verify which original Talker samples a word-interior cadence render changed."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from probe_native_cadence import HOP, RATE, segments, STRENGTHS
from probe_native_cadence_pcm import archive_pcm, packet_boundaries, WORD_EDGE_GUARD


def verify_edits(original, output, edits, protected_words, packets):
    previous_source = previous_output = 0
    for edit in edits:
        start, end = edit["source"]
        left, right = edit["output"]
        if (not previous_source <= start < end <= len(original)
                or not previous_output <= left < right <= len(output)
                or not any(a <= start < end <= b for a, b in protected_words)
                or not any(a <= start < end <= b for a, b in packets)
                or (right - left) - (end - start) != edit["applied_delta_samples"]):
            raise ValueError("Cadence edit crossed the registered word or packet boundary")
        if (not np.array_equal(original[previous_source:start], output[previous_output:left])
                or output[left] != original[start] or output[right - 1] != original[end - 1]):
            raise ValueError("Cadence changed protected PCM samples")
        previous_source, previous_output = end, right
    if not np.array_equal(original[previous_source:], output[previous_output:]):
        raise ValueError("Cadence changed samples after the last edited word interior")


def run(args):
    renders = read_pinned(args.renders, args.renders_sha256)
    stock = read_pinned(args.stock / "summary.json", renders["stock_sha256"])
    if not renders["word_interiors_only"]:
        raise ValueError("Expected a word-interior cadence render")
    sources = {row["id"]: row for row in stock["rows"]}
    originals, changed, edits_by_arm = {}, Counter(), Counter()
    for done, (case_id, case) in enumerate(renders["cases"].items(), 1):
        entry = sources[case["native"]]
        if case["native"] not in originals:
            originals[case["native"]] = archive_pcm(args.stock / f"{case['native']}.wav", entry)
        original = originals[case["native"]]
        packet_edges = packet_boundaries(entry["native_decoder_batches"], len(original))
        packets = list(zip(packet_edges[:-1], packet_edges[1:], strict=True))
        spans, _ = segments(case["anchors"], len(original) // HOP)
        word_interiors = [(first * HOP + WORD_EDGE_GUARD, last * HOP - WORD_EDGE_GUARD)
                          for first, last, kind in spans if kind == "word"]
        if set(case["arms"]) != {"stock", "matched", *STRENGTHS}:
            raise ValueError("Cadence render omitted a registered strength")
        for arm, asset in case["arms"].items():
            pcm_path = args.renders.parent / asset["file"]
            if arm in ("stock", "matched") and asset["sha256"] != entry["waveform_sha256"]:
                raise ValueError("Cadence zero strength changed the original WAV")
            if digest(pcm_path) != asset["sha256"]:
                raise ValueError("Cadence waveform differs from the registered digest")
            with wave.open(str(pcm_path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1, 2, RATE, asset["samples"]):
                    raise ValueError("Cadence changed the original PCM format or registered duration")
                output = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            edits = case["word_interior_edits"].get(arm, [])
            verify_edits(original, output, edits, word_interiors, packets)
            changed[arm] += asset["sha256"] != entry["waveform_sha256"]
            edits_by_arm[arm] += len(edits)
        print(f"progress {done}/{len(renders['cases'])} {case_id}", flush=True)
    write_json(args.out, {"renders_sha256": args.renders_sha256, "source_sha256": digest(Path(__file__)),
                          "pairs": len(renders["cases"]), "exact_stock": len(originals), "changed": changed,
                          "verified_interiors": edits_by_arm})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("renders", "stock", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--renders-sha256", required=True)
    run(cli.parse_args())
