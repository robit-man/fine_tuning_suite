"""Measure local spectral contrast before and after HiFT on matched training phones."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import audit_attack_phones as clocks
import audit_phone_context as context
import audit_phone_repeat as repeat
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from capture_attack_phones import waveform
from compare_eleven_word_boundaries import read_rows
from safetensors.numpy import load_file

LEVEL = 20 / np.log(10.0)
CHANNELS = ("incoming", "rendered", "reference", "roundtrip")


def contrast(x, centers):
    """Three neighboring regions on the same mel grid, insensitive to gain and linear tilt."""
    x = np.asarray(x, dtype=np.float64)
    bins = np.flatnonzero((centers >= 4000) & (centers < 4500))
    if (
        x.shape[-1] != 80
        or centers.shape != (80,)
        or not np.isfinite(x).all()
        or len(bins) != 3
        or not np.all(np.diff(centers) > 0)
        or bins[0] < 3
        or bins[-1] > 76
    ):
        raise ValueError("Expected 80 finite mel bins and three central filters")
    return LEVEL * (x[..., bins] - (x[..., bins - 3] + x[..., bins + 3]) / 2).mean(-1)


def group_values(rows, values):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["family"], r["pair"]].append(i)
    families = defaultdict(list)
    for (family, _), indices in groups.items():
        families[family].append(np.median(values[indices], axis=0))
    return {key: np.median(vals, axis=0) for key, vals in families.items()}


def summarize(rows, levels):
    if len(rows) != len(levels) or levels.shape != (len(rows), 4):
        raise ValueError("Missing measurements")
    delta = (levels[:, :2, None] - levels[:, None, 2:]).reshape(-1, 4)
    by_family = group_values(rows, np.column_stack((levels, delta)))
    count = sum(bool((v[4:] >= 3).all()) for v in by_family.values())
    centers = np.median(list(by_family.values()), axis=0) if by_family else None
    return {
        "positions": len(rows),
        "distinct_native": len({(r["native_sha256"], r["frame"]) for r in rows}),
        "families": len(by_family),
        "higher": count,
        "passes": len(by_family) >= 4 and count * 2 > len(by_family),
        "level_db": centers[:4].tolist() if by_family else None,
        "excess_db": centers[4:].tolist() if by_family else None,
        "by_family": {k: v.tolist() for k, v in by_family.items()},
    }


def breakdown(rows, levels):
    def collect(indices):
        groups = defaultdict(list)
        for i in indices:
            row = rows[i]
            groups[row["class"]].append(i)
            if row["category"] != "vowel":
                groups[row["category"]].append(i)
        return {
            k: summarize([rows[i] for i in index], levels[index])
            for k, index in groups.items()
        }

    sources, speakers = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        sources[r["source"]].append(i)
        speakers[r["speaker"]].append(i)
    result = {k: collect(indices) for k, indices in sources.items()}
    return {
        "sources": result,
        "speakers": {k: collect(indices) for k, indices in speakers.items()},
        "passes": all(
            result[k][label]["passes"]
            for k in ("provider", "human")
            for label in ("first", "later")
        ),
    }


def frontend(pins):
    import torch
    from torchaudio.functional import resample
    from vllm_omni.model_executor.models.cosyvoice3 import utils
    from vllm_omni.utils import audio

    if [digest(Path(m.__file__)) for m in (utils, audio)] != pins:
        raise ValueError("Changed frontend")
    centers = audio.mel_filter_bank(24000, 1920, 80).argmax(1).numpy() * 12.5

    def extract(signal, roundtrip=False):
        x = torch.tensor(signal, dtype=torch.float32)[None]
        if roundtrip:
            x = resample(resample(x, 24000, 16000), 16000, 24000)
        measured = utils.mel_spectrogram(
            x,
            n_fft=1920,
            num_mels=80,
            sampling_rate=24000,
            hop_size=480,
            win_size=1920,
            fmin=0,
            fmax=None,
            center=False,
        )[0].numpy()
        if measured.shape != (80, x.shape[1] // 480) or not np.isfinite(measured).all():
            raise ValueError("Changed features")
        return measured.T

    return centers, extract


def provenance(plan):
    root = Path(plan["previous"])
    folder = root / "within"
    rep = read_pinned(folder / "repeat.json", plan["repeat"])
    prev = read_pinned(folder / "repeat-plan.json", rep["plan_sha256"])
    data = read_pinned(folder / "context.json", plan["context"])
    original = read_pinned(folder / "plan.json", data["plan_sha256"])
    prior = read_pinned(root / "audit.json", original["audit"])
    native = read_pinned(root / "native/summary.json", plan["native"])
    schedule = read_pinned(root / "native-plan.json", native["plan_sha256"])
    if (
        plan["kind"] != "phone_mel_v1"
        or not rep["passes"]
        or rep["code_sha256"] != digest(Path(repeat.__file__))
        or data["code_sha256"] != digest(Path(context.__file__))
        or schedule["phone_audit"] != original["audit"]
        or prev["alignment"] != prior["aligned_sha256"]
        or not native["exact"] == len(native["rows"]) == 76
    ):
        raise ValueError("Unverified training evidence")
    _, items = clocks.inventory(root, prev["alignment"])
    lookup = {}
    for aligned, info in items.values():
        other, record = lookup.setdefault(info["sha256"], (aligned, info))
        if (
            other["words"] != aligned["words"]
            or record["family"] != info["family"]
            or record["role"] != info["role"]
        ):
            raise ValueError("Repeated waveform changed")
    takes = read_rows(folder / "extracted", "takes.jsonl", plan["labels"])
    speakers = {
        r["sha256"]: r["speaker"]
        for r in takes
        if r["split"] == "train" and r["provider"] == "ElevenLabs"
    }
    if len(speakers) != len(takes):
        raise ValueError("Invalid recording inventory")
    return data, prev["features"], lookup, native["rows"], speakers


def extract_profiles(plan):
    data, pins, lookup, natives, speakers = provenance(plan)
    centers, extract = frontend(pins)
    root = Path(plan["previous"])
    incoming = {}
    for row in natives:
        key = row["sha256"]
        path = root / "native" / (key + ".npz")
        if digest(path) != row["mel_sha256"] or key in incoming:
            raise ValueError("Invalid native state")
        with np.load(path, allow_pickle=False) as f:
            incoming[key] = f["mel"].T
    rows, features, cache = [], [], {}
    for source, group in data["groups"].items():
        for position in group["rows"]:
            if position["excluded"]:
                continue
            r = {
                name: position[name]
                for name in (
                    "native_sha256",
                    "reference_sha256",
                    "index",
                    "phone",
                    "category",
                    "symbol",
                    "frame",
                    "pair",
                    "family",
                )
            }
            a, b = r["native_sha256"], r["reference_sha256"]
            for pin, role in ((a, "native_" + source), (b, source)):
                aligned, spec = lookup[pin]
                word = aligned["words"][r["index"]]
                phone = word["phones"][r["phone"]]
                if (
                    spec["role"],
                    spec["family"],
                    word["word"],
                    phone["symbol"],
                    phone["category"],
                ) != (
                    role,
                    r["family"],
                    position["word"],
                    r["symbol"],
                    r["category"],
                ) or min(phone["posterior"], word["phones"][0]["posterior"]) < 0.5:
                    raise ValueError("Phone not supported")
                t = phone["sample_24k"] // 480
                if pin == a and t != r["frame"]:
                    raise ValueError("Shifted native frame")
                if pin not in cache:
                    audio = waveform(spec)
                    cache[pin] = (
                        extract(audio),
                        incoming[pin] if pin == a else extract(audio, True),
                    )
            n = r["frame"]
            r.update(
                source=source,
                reference_frame=t,
                speaker=speakers[b]
                if source == "provider"
                else spec["key"].split("_")[0],
            )
            r["class"] = (
                ("first" if r["phone"] == 0 else "later")
                if r["category"] == "vowel"
                else "consonant"
            )
            features.append(
                np.stack(
                    (cache[a][1][n], cache[a][0][n], cache[b][0][t], cache[b][1][t])
                )
            )
            rows.append(r)
            if len(rows) % 200 == 0:
                print(
                    f"{len(rows)}/{sum(g['admitted'] for g in data['groups'].values())} matched",
                    flush=True,
                )
    if len(rows) != sum(g["admitted"] for g in data["groups"].values()):
        raise ValueError("Incomplete paired features")
    print(f"{len(rows)}/{len(rows)} matched", flush=True)
    return rows, np.stack(features), centers


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    voice = Path(plan["voice"])
    if digest(voice) != plan["voice_sha256"]:
        raise ValueError("Different prompt")
    rows, features, centers = extract_profiles(plan)
    summary = breakdown(rows, contrast(features, centers))
    prompt = {}
    for key, mel in load_file(voice).items():
        if not key.startswith("prompt_mel."):
            continue
        x = mel[0].T
        active = x.max(1) >= np.median(x.max(1))
        values = contrast(x[active], centers)
        prompt[key] = {
            "frames": len(x),
            "above_median": int(active.sum()),
            "median_db": float(np.median(values)),
            "q10_q90": np.quantile(values, [0.1, 0.9]).tolist(),
        }
    args.out.mkdir(mode=0o700)
    path = args.out / "profiles.npz"
    np.savez_compressed(path, levels=features, centers=centers)
    write_json(
        args.out / "summary.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": plan["scope"],
            "channels": CHANNELS,
            "deltas": [
                "incoming-reference",
                "incoming-roundtrip",
                "rendered-reference",
                "rendered-roundtrip",
            ],
            "prompt": prompt,
            "profiles_sha256": digest(path),
            **summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
