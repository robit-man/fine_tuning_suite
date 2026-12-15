"""Check the observed frequency concentration on separate native training text."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import audit_phone_peaks as peaks
import extend_attack_training as extra
import numpy as np
from audit_opening_breath import digest, read_pinned, words, write_json


def mel_stats(frame, centers):
    bins = np.flatnonzero((centers >= 3000) & (centers < 7000))
    region = np.flatnonzero((centers >= 4000) & (centers < 4500))
    if not len(region) or not np.isfinite(frame).all() or frame.shape != centers.shape:
        raise ValueError("Invalid mel clock")
    strongest = bins[np.argmax(frame[bins])]
    neighbors = np.r_[region - len(region), region + len(region)]
    contrast = frame[region].max() - frame[neighbors].max()
    return float(centers[strongest]), float(contrast * 20 / np.log(10.0))


def observations(raw, incoming, out, labels, centers):
    if incoming.shape != out.shape or out.shape != (len(centers), len(raw) // 480):
        raise ValueError("Mismatched mel features")
    rows = []
    missing = Counter()
    for word in labels[1:]:
        for j, phone in enumerate(word["phones"]):
            center = phone["sample_24k"]
            if min(word["phones"][0]["posterior"], phone["posterior"]) < 0.5:
                missing["posterior"] += 1
                continue
            if center < 2400 or center + 2400 > len(raw):
                missing["context"] += 1
                continue
            power = (
                abs(np.fft.rfft(raw[center - 240 : center + 240] * np.hanning(480)))
                ** 2
            )
            if power[60:140].sum() <= 1e-15:
                missing["quiet"] += 1
                continue
            category = (
                "consonant"
                if phone["category"] != "vowel"
                else "later"
                if j
                else "first"
            )
            t = center // 480
            before, a = mel_stats(incoming[:, t], centers)
            after, b = mel_stats(out[:, t], centers)
            rows.append(
                {
                    "index": word["index"],
                    "phone": j,
                    "symbol": phone["symbol"],
                    "class": category,
                    "frame": t,
                    "peak": int(3000 + 50 * power[60:140].argmax()),
                    "incoming": before,
                    "out": after,
                    "incoming_db": a,
                    "out_db": b,
                    "change_db": b - a,
                }
            )
    return rows, dict(missing)


def summarize(records, category):
    by_script = {}
    for r in records:
        rows = [row for row in r["rows"] if row["class"] == category]
        if not rows:
            continue
        if r["id"] in by_script:
            raise ValueError("Repeated script")
        by_script[r["id"]] = {
            "total": len(rows),
            **{
                k: float(np.mean([4000 <= row[k] < 4500 for row in rows]))
                for k in ("peak", "incoming", "out")
            },
            **{
                k: float(np.median([row[k] for row in rows]))
                for k in ("incoming_db", "out_db", "change_db")
            },
        }
    if not by_script:
        raise ValueError("No support")
    n = len(by_script)
    hits = sum(v["peak"] >= 0.5 for v in by_script.values())
    mean = {
        k: float(np.mean([x[k] for x in by_script.values()]))
        for k in ("peak", "incoming", "out")
    }
    contrast = {
        k: float(np.median([x[k] for x in by_script.values()]))
        for k in ("incoming_db", "out_db", "change_db")
    }
    return {
        "scripts": n,
        "hits": hits,
        "positions": sum(x["total"] for x in by_script.values()),
        "fractions": mean,
        "contrast": contrast,
        "by_script": by_script,
        "passes": n >= 30 and mean["peak"] >= 0.6 and hits * 2 > n,
    }


def inputs(root, plan):
    data = read_pinned(root / "extra/summary.json", plan["extra"])
    prior = read_pinned(root / "extra-plan.json", data["plan_sha256"])
    if len(data["records"]) != 53 or data["code_sha256"] != digest(
        Path(extra.__file__)
    ):
        raise ValueError("Changed auxiliary inventory")
    aligned = read_pinned(root / "aligned.json", plan["alignment"])
    phone_plan, source = extra.alignment.evidence(root, aligned["capture_sha256"])
    blocked = {tuple(words(r["text"])) for r in source["rows"]}
    path = Path(phone_plan["dictionary"])
    if digest(path) != phone_plan["dictionary_sha256"]:
        raise ValueError("Changed dictionary")
    dictionary = extra.pronunciation_dictionary(path)
    folder = Path(prior["context"])
    incoming = read_pinned(folder / "capture/summary.json", prior["context_capture"])
    specs = read_pinned(folder / "plan.json", prior["context_plan"])["sets"]["train"]
    scripts = extra.index_by(
        read_pinned(Path(specs["path"]) / "stock/summary.json", specs["pins"]["stock"])[
            "rows"
        ],
        "id",
    )
    lattice = Path(prior["phones"])
    post = read_pinned(lattice, prior["phones_sha256"])
    samples = extra.index_by(
        [r for r in post["rows"] if r["cohort"] == "primary"], "case"
    )
    records = extra.index_by(
        [r for r in incoming["records"] if r["split"] == "train"], "id"
    )
    keep = extra.index_by(data["records"], "id")
    if (
        records.keys() != scripts.keys()
        or records.keys() != samples.keys()
        or set(keep) & data["omitted"].keys()
        or (set(keep) | data["omitted"].keys()) != scripts.keys()
    ):
        raise ValueError("Incomplete inventory")
    seen = set()
    for key in keep:
        tokens = tuple(words(scripts[key]["tagged_text"]))
        if tokens in seen or extra.overlaps(tokens, blocked):
            raise ValueError("Overlapping scripts")
        seen.add(tokens)
        item = samples[key]
        file = lattice.parent / (key + ".safetensors")
        if (
            item["pcm_sha256"] != scripts[key]["waveform_sha256"]
            or records[key]["waveform_sha256"] != item["pcm_sha256"]
            or digest(file) != item["posterior_sha256"]
        ):
            raise ValueError("Unverified waveform")
        labels, status = extra.alignment.align(
            tokens, extra.load_file(file)["posterior"], dictionary, source
        )
        if status != "aligned":
            raise ValueError("Unmapped script")
        clip, raw = extra.read_clip(folder / "capture", records[key])
        yield key, labels, clip["mel"], raw


def run(args):
    import torch
    from vllm_omni.model_executor.models.cosyvoice3 import utils
    from vllm_omni.utils import audio

    plan = read_pinned(args.plan, args.plan_sha256)
    result = read_pinned(args.plan.parent / "peaks.json", plan["peaks"])
    if (
        plan["kind"] != "repeat_4k_v1"
        or result["code_sha256"] != digest(Path(peaks.__file__))
        or [digest(Path(m.__file__)) for m in (utils, audio)] != plan["features"]
    ):
        raise ValueError("Changed experiment")
    centers = audio.mel_filter_bank(24000, 1920, 80).argmax(1).numpy() * 12.5
    records = []
    for i, (key, labels, incoming, raw) in enumerate(inputs(args.root, plan), 1):
        out = utils.mel_spectrogram(
            torch.tensor(raw, dtype=torch.float32)[None],
            n_fft=1920,
            num_mels=80,
            sampling_rate=24000,
            hop_size=480,
            win_size=1920,
            fmin=0,
            fmax=None,
            center=False,
        )[0].numpy()
        rows, missing = observations(raw, incoming, out, labels, centers)
        records.append({"id": key, "rows": rows, "omitted": missing})
        if i % 10 == 0 or i == 53:
            print(f"{i}/53", flush=True)
    summary = {k: summarize(records, k) for k in ("first", "later", "consonant")}
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "centers": centers.tolist(),
            "summary": summary,
            "records": records,
            "omitted": read_pinned(args.root / "extra/summary.json", plan["extra"])[
                "omitted"
            ],
            "passes": all(summary[k]["passes"] for k in ("first", "later")),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "root", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
