"""Compare natural and native attacks at their separate word clocks on training pairs."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, write_json
from audit_word_onset_texture import local_band_power, measure
from package_eleven_word_boundaries import envelope


def read_rows(folder, name, manifest_pin):
    manifest = folder / "CONTENTS.sha256"
    if digest(manifest) != manifest_pin:
        raise ValueError("Changed archive manifest")
    pins = {name: pin for pin, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    if digest(folder / name) != pins[name]:
        raise ValueError("Changed labels")
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


def summary(attack, bins):
    def rms(subset):
        if any(x is None for x in subset):
            return None
        return float(10 * np.log10(np.mean(10 ** (np.array(subset) / 10))))

    return {
        "pre_dbfs": rms(bins[0:8]),
        "post_dbfs": rms(bins[8:16]),
        "step_ratio": attack["step_to_local_p99"],
        "high_delta_db": attack["high_band_delta_db"],
        "burst_ms": attack["high_band_burst_ms"],
    }


def aggregate(items):
    if not items:
        raise ValueError("No measured examples")
    result = {"pairs": len({w["pair"] for w in items}), "words": len(items)}
    for key in items[0]["provider"]:
        cases = defaultdict(list)
        for row in items:
            a, b = row["provider"][key], row["native"][key]
            if a is not None and b is not None:
                cases[row["family"]].append((a, b, b - a))
        if not cases:
            raise ValueError(f"No comparable measurements for {key}")
        result[key] = {
            "families": len(cases),
            "comparisons": sum(map(len, cases.values())),
            "provider_native_paired_delta": np.median(
                [np.median(group, axis=0) for group in cases.values()], axis=0
            ).tolist(),
        }
    return result


def run(args):
    words = read_rows(args.corpus, "words.jsonl", args.manifest_sha256)
    data = {(r["id"], r["index"]): r for r in words}
    pairs = read_rows(args.paired, "paired.jsonl", args.paired_manifest_sha256)
    if len(data) != len(words) or len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate word or paired take")
    examples = []
    for i, p in enumerate(pairs, 1):
        native = p["native"]
        path = args.paired / native["file"]
        if (
            not path.resolve(strict=True).is_relative_to(args.paired.resolve())
            or p["split"] != "train"
            or p["provider"]["split"] != "train"
            or not p["provider"]["synthetic"]
        ):
            raise ValueError("Invalid training pair")
        pcm = pcm16(path, native["sha256"])
        bands = local_band_power(pcm)
        for item in p["words"]:
            if not item["lexical_eligible"]:
                continue
            word = data[(p["provider"]["id"], item["index"])]
            if (
                word["training_weight"] <= 0
                or word["word"] != item["word"]
                or not native["lexical_exact_both"]
                or word["alignment"] != item["provider_span"]
                or word["family"] != p["family"]
                or not p["provider"]["lexical_exact_both"]
            ):
                raise ValueError("Untrusted paired word")
            span = item["native_span"]
            start = span["ctc"]["start_s"]
            atom = measure(pcm, start, min(span["whisper"][1], len(pcm) / 24000), *bands)
            if atom is None:
                raise ValueError("Missing native attack")
            examples.append(
                {
                    "position": word["index"],
                    "word": word["word"],
                    "family": word["family"],
                    "pair": p["id"],
                    "provider": summary(word["attack"], word["rms_5ms_dbfs"]),
                    "native": summary(atom, envelope(pcm, start)),
                }
            )
        print(f"{i}/{len(pairs)} {p['id']}", flush=True)
    result = {
        "first": aggregate([r for r in examples if r["position"] == 0]),
        "interior": aggregate([r for r in examples if r["position"] > 0]),
    }
    write_json(
        args.out,
        {
            "result": result,
            "observations": examples,
            "paired_sha256": digest(args.paired / "paired.jsonl"),
            "words_sha256": digest(args.corpus / "words.jsonl"),
            "method": "Median per script family then median across families. Absolute pre and post RMS on individual 40 ms windows around each CTC anchor. No waveform subtraction. Training-only descriptive statistics.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("corpus", "paired", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest-sha256", "paired-manifest-sha256"):
        cli.add_argument("--" + key, required=True)
    run(cli.parse_args())
