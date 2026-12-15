"""Measure how many matched pauses can support native training, without assuming silence."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_pause_context import FRAME, energy, regions
from compare_eleven_word_boundaries import read_rows
from fit_emitted_pause_boundary import HOP, clock_labels
from label_transition_context import checked_audio, index_by


def interior(wave, text, ctc, whisper):
    reference = words(text)
    ends = np.arange(1, len(wave) // FRAME * 2 + 1) * HOP
    labels, sites, _ = clock_labels(ends, reference, ctc, whisper)
    _, core, speech = regions(labels, sites)
    support = supported_words(text, ctc, whisper)
    levels = energy(wave)
    by_site = {}
    for i in np.flatnonzero(core):
        j = int(sites[2 * i])
        if not 0 < j < len(reference):
            raise ValueError("Invalid word index")
        entry = by_site.setdefault(
            j, dict(index=j, supported={j - 1, j} <= support.keys(), frames=[])
        )
        entry["frames"].append(
            dict(index=int(i), **{k: round(float(v[i]), 5) for k, v in levels.items()})
        )
    return dict(
        sites=list(by_site.values()),
        speech_frames=int(speech.sum()),
        speech_reference_dbfs=float(np.median(levels["rms"][speech]))
        if speech.any()
        else None,
    )


def pair_sites(native, human):
    def eligible(rows):
        return {r["index"] for r in rows if r["supported"] and r["frames"]}

    return sorted(eligible(native) & eligible(human))


def contrast(row, site):
    """Compare typical pause power relative to each recording's speech level."""

    def levels(arm):
        r = row[arm]
        frames = index_by(r["sites"], "index")[site]["frames"]
        if not frames or not r["speech_frames"] or r["speech_reference_dbfs"] is None:
            raise ValueError("No speech reference or pause support")
        return {
            k: float(np.median([f[k] for f in frames])) - r["speech_reference_dbfs"]
            for k in ("low", "speech_band", "high", "rms")
        }

    a, b = levels("native"), levels("human")
    return dict(index=site, native=a, human=b, difference={k: a[k] - b[k] for k in a})


def inventory(p):
    root = Path(p["base"])
    archive = read_pinned(root / "pairs.json", p["pairs"])
    pairs = archive["rows"]
    # The CTC log retains the original collection's filenames. The paired
    # archive has its own recording IDs and paths, linked by the audio digest.
    catalog = index_by(
        read_pinned(root / "catalog.json", archive["catalog_sha256"])["cases"], "id"
    )
    transcripts = index_by(
        read_pinned(root / "whisper.json", p["whisper"])["rows"], "id"
    )
    held = read_pinned(Path(p["diagnostic"]), p["times"])["rows"]
    banned = {tuple(words(r["text"])) for r in held}
    banned.update(tuple(words(r["text"])) for r in pairs if r["split"] != "train")
    speakers = {r["speaker"] for r in pairs if r["split"] != "train"}
    provider = Path(p["provider"])
    takes = index_by(read_rows(provider, "takes.jsonl", p["manifest"]), "id")
    annotations = index_by(read_rows(provider, "pauses.jsonl", p["manifest"]), "id")
    if takes.keys() != annotations.keys():
        raise ValueError("Missing synthetic labels")
    references = []
    for key, take in takes.items():
        labels = annotations[key]
        if (
            take["sha256"] != labels["sha256"]
            or not take["synthetic"]
            or take["provider"] != "ElevenLabs"
        ):
            raise ValueError("Changed synthetic label provenance")
        references.append(
            dict(
                id=key,
                sites=sorted(
                    {labels["sites"][i] for i in labels["eligible_interiors"]}
                ),
                excluded=tuple(words(take["text"])) in banned,
            )
        )
    out = []
    seen = set()
    for key, case in index_by(pairs, "id").items():
        if case["split"] != "train":
            continue
        text = case["text"]
        if tuple(words(text)) in banned or case["speaker"] in speakers:
            raise ValueError("Diagnostic or validation overlap")
        row = dict(id=key, text=text, speaker=case["speaker"])
        for arm in ("native", "human"):
            take = case[arm]
            c = take["ctc"]
            w = transcripts[take["id"]]
            source = catalog[take["id"]]
            if (
                take["id"] != key + "-" + arm
                or source["text"] != text
                or source["waveform_sha256"] != c["hash"]
                or c["hash"] != w["input_sha256"]
                or c["hash"] in seen
                or w["reference"] != text
                or source["file"] != "audio/" + take["id"] + ".wav"
            ):
                raise ValueError("Unpaired or repeated training audio")
            seen.add(c["hash"])
            wave = checked_audio(root, source["file"], c["hash"])
            if len(wave) != source["samples"]:
                raise ValueError("Incomplete recording")
            row[arm] = dict(sha256=c["hash"], **interior(wave, text, c, w))
        row["shared"] = pair_sites(row["native"]["sites"], row["human"]["sites"])
        row["contrasts"] = [contrast(row, i) for i in row["shared"]]
        out.append(row)
    if not out:
        raise ValueError("No training pairs")
    return dict(rows=out, synthetic_reference_only=references)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write_json(
        args.out,
        dict(
            plan_sha256=args.plan_sha256,
            code_sha256=digest(Path(__file__)),
            **inventory(read_pinned(args.plan, args.plan_sha256)),
        ),
    )
