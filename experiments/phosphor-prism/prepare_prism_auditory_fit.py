"""Prepare label-swapped native audio supervision from the existing grouped acoustic corpora."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluate_auditory_grounding import LETTERS, digest, order, question_for


def freeze(args):
    payload = args.manifest.read_bytes()
    if digest(payload) != args.manifest_sha256:
        raise ValueError("the source auditory training inventory changed")
    source = json.loads(payload)
    if source["schema"] != "robit.sophon-auditory-choice-fit.v1":
        raise ValueError("unexpected auditory supervision source")
    grouped = defaultdict(lambda: defaultdict(list))
    splits_by_group = {}
    audio = {}
    holdout = json.loads(args.holdout.read_bytes())
    if digest(args.holdout.read_bytes()) != args.holdout_sha256 or holdout["inventory_sha256"] != source["inventory_sha256"]:
        raise ValueError("the auditory training and held-out inventory identities differ")
    held_groups = {case[arm]["group_id"] for case in holdout["cases"] for arm in ("reference", "replacement")}
    held_wavs = {case[arm]["sha256"] for case in holdout["cases"] for arm in ("reference", "replacement")}
    for row in source["cases"]:
        split = row["split"]
        group = row["group_id"]
        if (split not in ("train", "validation") or group in held_groups or row["sha256"] in held_wavs
                or splits_by_group.setdefault(group, split) != split or row["id"] in audio):
            raise ValueError(f"the auditory source crosses splits or duplicates a recording: {row['id']}")
        grouped[row["corpus"], split][row["label"]].append(row["id"])
        audio[row["id"]] = {k: row[k] for k in ("corpus", "audio", "sha256", "source_license", "split", "group_id", "label")}
    if set(grouped) != {(kind, split) for kind in ("esc50", "fsdd") for split in ("train", "validation")}:
        raise ValueError("require both corpora in both fitting partitions")
    pairs = []
    for (kind, split), buckets in sorted(grouped.items()):
        labels = sorted(buckets)
        if len(labels) != 10 or len({len(ids) for ids in buckets.values()}) != 1:
            raise ValueError(f"require a balanced ten-label source: {kind}/{split}")
        for index, label in enumerate(labels):
            changed = labels[(index + 1) % len(labels)]
            for first, second in zip(buckets[label], buckets[changed], strict=True):
                decoys = sorted((v for v in labels if v not in (label, changed)), key=lambda v: order(first, v))[:2]
                choices = sorted([label, changed, *decoys], key=lambda v: order(f"prism-fit-options:{first}", v))
                pairs.append({"prompt": question_for(kind, choices), "split": split, "audio_ids": [first, second],
                              "answers": [LETTERS[choices.index(v)] for v in (label, changed)]})
    with args.out.open("x") as handle:
        json.dump({"schema": "robit.prism-auditory-pair-fit.v1", "source_sha256": args.manifest_sha256,
                   "holdout_sha256": args.holdout_sha256, "audio": audio, "pairs": pairs}, handle, indent=2)
        handle.write("\n")


def extract(args):
    import torch
    import transformers

    from training_suite.models.acoustic_input import encode_qwen_waveform
    from training_suite.models.native_omni_towers import load_pinned_omni_audio_tower
    from training_suite.sophon_native_server import configure_scoped_cuda, read_profile
    from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
    from training_suite.training.audio_bridge_data import _read_resampled

    data = args.manifest.read_bytes()
    if digest(data) != args.manifest_sha256:
        raise ValueError("the frozen acoustic pair recipe changed")
    manifest = json.loads(data)
    if manifest["schema"] != "robit.prism-auditory-pair-fit.v1":
        raise ValueError("unexpected paired auditory data schema")
    profile = read_profile(args.profile)
    pins = profile["donor_safetensors"]
    provenance = {"donor": pins, "features": "native_omni_before_proj2", "resampling": "suite_read_resampled",
                  "code_sha256": digest(Path(__file__).read_bytes()), "torch": str(torch.__version__),
                  "transformers": transformers.__version__}
    identity = sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    encoder, tensors = load_pinned_omni_audio_tower(profile["donor_config"], pins, device="cuda:0")
    extractor = transformers.AutoFeatureExtractor.from_pretrained(profile["donor_config"], local_files_only=True)
    cache = AcousticFeatureCache(args.cache, extractor_sha256=identity, output_width=1280)
    roots = {"esc50": args.esc50.resolve(strict=True), "fsdd": args.fsdd.resolve(strict=True)}
    args.ready.touch(exist_ok=False)
    with torch.inference_mode():
        for row in manifest["audio"].values():
            root = roots[row["corpus"]]
            path = (root / row["audio"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"an audio file escapes its pinned dataset: {path}")
            cache.get(path, audio_sha256=row["sha256"],
                      encode=lambda media: encode_qwen_waveform(_read_resampled(media), extractor, encoder))
    with args.out.open("x") as handle:
        json.dump({"manifest_sha256": args.manifest_sha256, "extractor_sha256": identity, "provenance": provenance,
                   "tensors": tensors, "audio_items": len(manifest["audio"]), "pairs": len(manifest["pairs"]),
                   "cache": str(args.cache.resolve())}, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze")
    prepare.add_argument("--holdout", type=Path, required=True)
    prepare.add_argument("--holdout-sha256", required=True)
    execution = commands.add_parser("extract")
    for name in ("profile", "esc50", "fsdd", "cache", "ready"):
        execution.add_argument(f"--{name}", type=Path, required=True)
    execution.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    for command in (prepare, execution):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else extract)(args)


if __name__ == "__main__":
    main()
