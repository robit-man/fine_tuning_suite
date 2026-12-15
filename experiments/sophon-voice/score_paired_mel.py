"""Score the original-clock PCM of paired mel corrections, including unmatched scripts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import align_attack_phones as alignment
import audit_paired_mel as features
import numpy as np
import replay_paired_mel as replay
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_pause_context import energy, regions


def encoder(plan, spec):
    from torchaudio.functional import resample
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    manifest = Path(plan["model_manifest"])
    model = read_pinned(manifest, plan["model_sha256"])
    folder = manifest.with_name("phone-model")
    for entry in model["files"]:
        if digest(folder / entry["name"]) != entry["sha256"]:
            raise ValueError("Changed phone encoder")
    path = Path(plan["dictionary"])
    if digest(path) != plan["dictionary_sha256"]:
        raise ValueError("Changed pronunciation dictionary")
    dictionary = alignment.ctc.pronunciation_dictionary(path)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(folder, local_files_only=True)
    network = (
        Wav2Vec2ForCTC.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        )
        .float()
        .cpu()
        .eval()
    )
    rate = extractor.sampling_rate
    stride, field = alignment.capture.convolution_clock(
        network.config.conv_kernel, network.config.conv_stride
    )
    if (rate, stride, field) != (spec["rate"], spec["stride"], spec["field"]):
        raise ValueError("Changed clock")

    def measure(signal, text):
        raw = resample(torch.tensor(signal, dtype=torch.float32), 24000, rate)
        x = extractor(raw.numpy(), sampling_rate=rate, return_tensors="pt").input_values
        post = network(x).logits[0].softmax(-1).numpy()
        return alignment.align(words(text), post, dictionary, spec)

    return measure


def positions(labels, samples):
    keep, omitted = [], Counter()
    for word in labels[1:]:
        for j, phone in enumerate(word["phones"]):
            t = phone["sample_24k"]
            if min(phone["posterior"], word["phones"][0]["posterior"]) < 0.5:
                omitted["posterior"] += 1
                continue
            if t < 2400 or t + 2400 > samples:
                omitted["context"] += 1
                continue
            category = (
                "consonant"
                if phone["category"] != "vowel"
                else ("later" if j else "first")
            )
            keep.append(
                {
                    "class": category,
                    "word": word["word"],
                    "index": word["index"],
                    "symbol": phone["symbol"],
                    "phone": j,
                    "frame": t // 480,
                    "sample": t,
                    "posterior": phone["posterior"],
                }
            )
    return keep, dict(omitted)


def checked_audio(root, row, stock):
    result = {}
    if set(row["arms"]) != {"stock", "zero", "half", "full"} or row["samples"] != len(
        stock
    ):
        raise ValueError("Unexpected native clock")
    for key, entry in row["arms"].items():
        name = entry["file"]
        if (
            Path(name).name != name
            or name != row["id"] + "-" + key + ".wav"
            or any(entry[k] != row["arms"]["stock"][k] for k in ("pitch", "excitation"))
        ):
            raise ValueError("Changed source or pitch")
        wave = pcm16(root / name, entry["sha256"])
        if len(wave) != len(stock) or (
            key in ("stock", "zero")
            and (
                entry["sha256"] != row["stock_sha256"]
                or not np.array_equal(wave, stock)
            )
        ):
            raise ValueError("Incomplete comparison")
        result[key] = wave
    return result


def acoustic_checks(metrics, arm):
    if arm not in ("half", "full"):
        raise ValueError("Invalid correction strength")
    threshold = 0.25 if arm == "half" else 0.5
    checks = {
        k: metrics[k]["scripts"] >= 16 and metrics[k]["median_db"] >= threshold
        for k in ("first", "later")
    }
    checks.update(
        consonant=metrics["consonant"]["median_absolute_db"] < 0.5,
        speech_p99=metrics["p99_db"] <= 1,
        active_speech=metrics["worst_loss_db"] <= 6,
    )
    return checks


def aggregate(results, arm):
    subset = defaultdict(list)
    scripts = Counter()
    for r in results:
        classes = set()
        for phone in r["phones"]:
            classes.add(phone["class"])
            subset[phone["class"]].append(phone["stock"] - phone[arm])
        scripts.update(classes)
    metrics = {}
    for k in ("first", "later", "consonant"):
        vector = np.array(subset[k])
        if not len(vector):
            raise ValueError("No supported phone observations")
        metrics[k] = {
            "scripts": scripts[k],
            "positions": len(vector),
            "median_db": float(np.median(vector)),
            "median_absolute_db": float(np.median(np.abs(vector))),
            "above_half": int((vector >= 0.5).sum()),
            "below_minus_half": int((vector <= -0.5).sum()),
        }
    speech = np.concatenate([r[arm]["speech"] for r in results])
    active = np.concatenate([r[arm]["active"] for r in results])
    metrics.update(
        p99_db=float(np.quantile(abs(speech), 0.99)),
        worst_loss_db=float(active.max()),
        speech_frames=len(speech),
        active_frames=len(active),
    )
    return metrics


def measurements(results):
    arms = {arm: aggregate(results, arm) for arm in ("half", "full")}
    ordered = arms["full"]["first"]["median_db"] > arms["half"]["first"]["median_db"]
    for arm, metrics in arms.items():
        metrics["checks"] = {**acoustic_checks(metrics, arm), "ordered": ordered}
    return arms


@torch.inference_mode()
def score(args):
    torch.set_num_threads(4)
    root = args.root
    folder = root / args.split
    renders = read_pinned(folder / "renders.json", args.renders_sha256)
    if (
        renders["code_sha256"] != digest(Path(replay.__file__))
        or renders["split"] != args.split
    ):
        raise ValueError("Unexpected replay")
    plan = read_pinned(root / "replay-plan.json", renders["plan_sha256"])
    _, centers, inputs, training, spec, blocked = replay.prepare(root, plan)
    prev = Path(inputs["previous"]) / "within"
    rep = read_pinned(prev / "repeat.json", inputs["repeat"])
    frontend = read_pinned(prev / "repeat-plan.json", rep["plan_sha256"])
    banks, extract = features.frontend(frontend["features"])
    if not np.array_equal(banks, centers):
        raise ValueError("Different mel analysis")
    measure = encoder(training, spec)
    results = []
    counts = Counter()
    inventory = replay.verified_inputs(plan, args.split, blocked)
    for i, (row, (key, source, clip, original, _)) in enumerate(
        zip(renders["rows"], inventory, strict=True), 1
    ):
        if (
            key != row["id"]
            or row["text"] != source["tagged_text"]
            or row["stock_sha256"] != source["waveform_sha256"]
        ):
            raise ValueError("Changed original speech")
        waves = checked_audio(folder, row, original)
        labels, status = measure(waves["stock"], row["text"])
        counts[status] += 1
        phones, missing = positions(labels, len(original))
        speech = regions(clip["labels"], clip["sites"])[2]
        levels = energy(original)["speech_band"]
        active = speech & (levels >= -50)
        result = {
            "id": key,
            "alignment": status,
            "words": len(words(row["text"])),
            "omitted": missing,
            "phones": phones,
        }
        for arm in ("stock", "half", "full"):
            audio = waves[arm]
            contrast = features.contrast(extract(audio), centers)
            for phone in phones:
                phone[arm] = float(contrast[phone["frame"]])
            if arm != "stock":
                difference = levels - energy(audio)["speech_band"]
                result[arm] = {
                    "speech": difference[speech].tolist(),
                    "active": difference[active].tolist(),
                }
        results.append(result)
        print(f"{i}/32 {key} {status}", flush=True)
    write_json(
        root / (args.split + "-acoustic.json"),
        {
            "code_sha256": digest(Path(__file__)),
            "renders_sha256": args.renders_sha256,
            "plan_sha256": renders["plan_sha256"],
            "split": args.split,
            "alignment": dict(counts),
            "arms": measurements(results),
            "rows": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    cli.add_argument("--renders-sha256", required=True)
    score(cli.parse_args())
