"""Adapt the native audio connector on cached evidence swaps and existing speech/tool rehearsal."""

import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate_auditory_grounding import digest
from fit_qwen4_acoustic_connector import fit_cached_examples, load_examples
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
from training_suite.training.acoustic_projection import AcousticExample, scheduled_examples


def build_examples(recipe_path, esc50, fsdd):
    recipe = json.loads(recipe_path.read_text())
    if recipe["schema"] != "robit.prism-native-auditory-fit.v1":
        raise ValueError("unknown paired audio recipe")
    inputs = {}
    for role, identity in recipe["inputs"].items():
        path = Path(identity["path"])
        if digest(path.read_bytes()) != identity["sha256"]:
            raise ValueError(f"a pinned auditory fit input changed: {role}")
        inputs[role] = path
    base, train, validation, tools, evaluation = load_examples(inputs["retention"])
    feature_report = json.loads(inputs["features"].read_text())
    pairs = json.loads(inputs["pairs"].read_text())
    if (feature_report["manifest_sha256"] != recipe["inputs"]["pairs"]["sha256"]
            or feature_report["audio_items"] != len(pairs["audio"])):
        raise ValueError("the cached features do not cover the frozen paired audio cohort")
    cache = AcousticFeatureCache(Path(feature_report["cache"]), extractor_sha256=feature_report["extractor_sha256"],
                                 output_width=1280)
    roots = {"esc50": esc50.resolve(strict=True), "fsdd": fsdd.resolve(strict=True)}
    examples = {"train": [], "validation": []}
    used = Counter()

    def unavailable(path):
        raise FileNotFoundError(f"the native feature must already be cached: {path.name}")

    for index, pair in enumerate(pairs["pairs"]):
        first = pairs["audio"][pair["audio_ids"][0]]
        split = pair["split"]
        group = (split, first["corpus"], first["label"])
        if used[group] >= recipe["pairs_per_label"][split]:
            continue
        used[group] += 1
        messages = [{"role": "user", "content": pair["prompt"]}]
        for arm, (wav_id, expected) in enumerate(zip(pair["audio_ids"], pair["answers"], strict=True)):
            wav = pairs["audio"][wav_id]
            kind = wav["corpus"]
            path = (roots[kind] / wav["audio"]).resolve(strict=True)
            if not path.is_relative_to(roots[kind]) or wav["split"] != split:
                raise ValueError("the paired example crossed a dataset or split boundary")
            tensor = cache.get(path, audio_sha256=wav["sha256"], encode=unavailable)
            examples[split].append(AcousticExample(messages, expected, tensor, target_kind=kind,
                                                   source_id=f"auditory-pair-{index}-{arm}"))
    if len(used) != 40 or any(count != recipe["pairs_per_label"][group[0]] for group, count in used.items()):
        raise ValueError("the fit needs the declared examples for each label and partition")
    cycle = [kind for index, anchor in enumerate(base["sample_cycle"])
             for kind in (anchor, "esc50" if index % 2 == 0 else "fsdd")]
    effective = {**base, **{name: recipe[name] for name in ("updates", "save_every", "learning_rate")},
                 "sample_cycle": cycle}
    evaluation = {**evaluation, **{kind: [row for row in examples["validation"] if row.target_kind == kind]
                                   for kind in roots}}
    targets = train + examples["train"]
    scheduled = scheduled_examples(targets + tools * base["teacher_repeat"], cycle, recipe["updates"], base["seed"])
    if not set(range(len(train), len(targets))) <= set(scheduled):
        raise ValueError("the training run must visit both acoustic arms of every selected training prompt")
    return (effective, targets, validation, tools, evaluation), inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "esc50", "fsdd", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data, paths = build_examples(args.recipe, args.esc50, args.fsdd)
    if not args.resume:
        args.out.mkdir(mode=0o700)
    if args.cuda_memory_limit_mib is None:
        if args.resume:
            parser.error("resume requires the broker-scoped CUDA memory limit")
        (args.out / "preflight.json").write_text(json.dumps({"training_examples": len(data[1]),
            "rehearsal_examples": len(data[3]), "validation_groups": {name: len(rows) for name, rows in data[4].items()},
            "updates": data[0]["updates"], "scope": "verified cached inputs and deterministic schedule"}, indent=2) + "\n")
        return
    profile = read_profile(paths["profile"])
    if profile["connector"] != Path(data[0]["initial_connector"]).resolve() or "adapter" in profile["qwen4"]:
        raise ValueError("the paired audio fit requires the agreed frozen decoder and connector initializer")
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(profile, None)
    (args.out / "ready").touch()
    _, report = fit_cached_examples(backplane, args.recipe, state=args.out / "state.pt", checkpoint=args.out / "connector",
                                    resume=args.resume, examples=data)
    (args.out / "summary.json").write_text(json.dumps({"runtime": runtime, "fit": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
