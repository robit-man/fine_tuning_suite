"""Read training-only speech pairs and capture phone probabilities without any word timestamps."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_pause_phones import convolution_clock
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from safetensors.numpy import save_file


def sources(plan):
    root, archive, context = (Path(plan[k]) for k in ("burst", "paired", "context"))
    clock = read_pinned(root / "repro/clock.json", plan["clock_sha256"])
    control = read_pinned(root / "repro/controls.json", clock["controls_sha256"])
    levels = {
        k: read_pinned(root / file, control[k + "_sha256"])
        for k, file in (("human", "human.json"), ("provider", "levels.json"))
    }
    for k, data in levels.items():
        if len(data["observations"]) != plan["comparisons"][k] or data["missing"]:
            raise ValueError("Unexpected training membership")
    parent = read_pinned(root / "pairs.json", levels["provider"]["measurements_sha256"])
    corpus = root / "extracted"
    takes = index_by(read_rows(corpus, "takes.jsonl", parent["manifest_sha256"]), "id")
    pairs = index_by(read_rows(archive, "paired.jsonl", parent["paired_manifest_sha256"]), "id")
    labels = read_pinned(context / "labels.json", levels["human"]["labels_sha256"])
    original = read_pinned(context / "plan.json", labels["plan_sha256"])
    inputs = read_pinned(context / "inputs.json", original["inputs_sha256"])
    return levels, corpus, archive, takes, pairs, inputs


def inventory(plan):
    levels, corpus, archive, takes, pairs, inputs = sources(plan)
    if plan["kind"] != "onset_phones_v1":
        raise ValueError("Invalid experiment")

    def read(key):
        spec = inputs[key]
        return read_pinned(Path(spec["path"]), spec["sha256"])

    rows = {}

    def add(role, key, text, root, name, sha, family):
        section = rows.setdefault(role, {})
        item = {
            "role": role,
            "key": key,
            "family": family,
            "text": text,
            "root": str(root),
            "file": name,
            "sha256": sha,
        }
        if section.setdefault(key, item) != item:
            raise ValueError("Conflicting training audio")

    for key, row in takes.items():
        if (
            row["split"] != "train"
            or not row["synthetic"]
            or row["provider"] != "ElevenLabs"
            or row["model_id"] != "eleven_v4"
        ):
            raise ValueError("Expected original training take")
        add("provider", key, row["text"], corpus, row["file"], row["sha256"], row["family"])
    for key, pair in pairs.items():
        ref, native = pair["provider"], pair["native"]
        take = takes[ref["id"]]
        if (
            pair["split"] != "train"
            or ref["split"] != "train"
            or ref["sha256"] != take["sha256"]
            or pair["family"] != take["family"]
            or words(pair["text"]) != words(take["text"])
        ):
            raise ValueError("Unexpected native pair")
        add("native_provider", key, pair["text"], archive, native["file"], native["sha256"], pair["family"])
    scripts = read("plan")["references"]
    files = {role: index_by(read(role + "_ctc")["rows"], "parent") for role in ("native", "human")}
    for item in levels["human"]["observations"]:
        family = item["family"]
        ref = scripts[family]
        if item["pair"] not in {
            p[k] for p in ref["contrast_rows"] if p["split"] == "train" for k in ("neutral", "directed")
        }:
            raise ValueError("Human take outside training")
        for name, role, key in (("native_human", "native", family), ("human", "human", item["pair"])):
            meta = files[role][key]
            root = Path(inputs[role + "_ctc"]["path"]).parents[1] / "audio"
            if Path(meta["file"]).parent != Path("audio"):
                raise ValueError("Unexpected speech path")
            add(name, key, ref["text"], root, Path(meta["file"]).name, meta["hash"], family)
    if {k: len(v) for k, v in rows.items()} != plan["scripts"]:
        raise ValueError("Incorrect recording counts")
    return [item for section in rows.values() for item in section.values()]


def waveform(row):
    return checked_audio(Path(row["root"]), row["file"], row["sha256"])


def capture(args):
    import torch
    from torchaudio.functional import resample
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    plan = read_pinned(args.plan, args.plan_sha256)
    items = inventory(plan)
    model_file = Path(plan["model_manifest"])
    spec = read_pinned(model_file, plan["model_sha256"])
    base = model_file.with_name("phone-model")
    for row in spec["files"]:
        path = base / row["name"]
        if digest(path) != row["sha256"] or path.stat().st_size != row["size"]:
            raise ValueError("Phone model asset changed")
    tokens = read_pinned(base / "vocab.json", next(x["sha256"] for x in spec["files"] if x["name"] == "vocab.json"))
    torch.set_num_threads(4)
    model = Wav2Vec2ForCTC.from_pretrained(base, local_files_only=True, use_safetensors=True).float().cpu().eval()
    frontend = Wav2Vec2FeatureExtractor.from_pretrained(base, local_files_only=True)
    rate = frontend.sampling_rate
    stride, field = convolution_clock(model.config.conv_kernel, model.config.conv_stride)
    if tokens["<pad>"] != model.config.pad_token_id or set(tokens.values()) != set(range(model.config.vocab_size)):
        raise ValueError("Different phone inventory")
    args.out.mkdir(mode=0o700)
    cached = {}
    with torch.inference_mode():
        for i, item in enumerate(items, 1):
            audio = waveform(item)
            key = item["sha256"]
            if key not in cached:
                pcm = resample(torch.from_numpy(audio.astype(np.float32)), 24000, rate)
                values = frontend(pcm.numpy(), sampling_rate=rate, return_tensors="pt").input_values
                post = model(values).logits[0].softmax(-1).numpy()
                expected = (len(pcm) - field) // stride + 1
                if post.shape != (expected, len(tokens)) or not np.isfinite(post).all():
                    raise ValueError("Incomplete lattice")
                path = args.out / (key + ".safetensors")
                save_file({"posterior": post}, str(path))
                cached[key] = {"frames": expected, "posterior_sha256": digest(path)}
            item.update(cached[key], samples=len(audio))
            print(f"{i}/{len(items)} {item['role']} {item['key']}", flush=True)
    write_json(
        args.out / "summary.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "device": "cpu",
            "precision": "float32",
            "repository": spec["repository"],
            "revision": spec["revision"],
            "rate": rate,
            "stride": stride,
            "field": field,
            "vocabulary": tokens,
            "unique": len(cached),
            "counts": dict(Counter(x["role"] for x in items)),
            "rows": items,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("plan", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    capture(cli.parse_args())
