"""Bind recorded pitch targets to the emitted native Talker trajectories."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import index
from training_suite.training.sophon_voice.data import transcript_digest


def run(args):
    sources = {name: read_pinned(getattr(args, name), getattr(args, name + "_sha256"))
               for name in ("optimizer", "targets", "pitch", "stock")}
    optimizer, targets, pitch, stock = (sources[name] for name in sources)
    if optimizer["capture_sha256"] != args.stock_sha256 or optimizer["pairs_sha256"] != targets["pairs_sha256"]:
        raise ValueError("native captures and recovered targets must match the original optimizer registration")

    train, check = (set(optimizer["groups"][name]) for name in ("train", "validation"))
    links = optimizer["links"]
    pairs = index([row["pair"] for row in targets["rows"]], "id")
    if train & check or train | check != links.keys() or links.keys() != pairs.keys():
        raise ValueError("optimizer cohorts do not partition the target pairs")
    if {links[key]["text_sha256"] for key in train} & {links[key]["text_sha256"] for key in check}:
        raise ValueError("optimizer cohorts share scripts")

    captures = index(stock["rows"], "id")
    by_recording = index(pairs.values(), "human_recording")
    trajectories, examples = {}, {}
    for context in pitch["rows"]:
        pair = by_recording[context["recordings"]["human_directed"]]
        key = pair["id"]
        link = links[key]
        name = link["native_reference"]
        capture = captures[name]
        sequence = words(capture["tagged_text"])
        position = context["word_index"]
        if (context["recordings"]["native"], context["actor"], context["style"], context["script_sha256"]) != (
                name, link["speaker_id"], link["style"], link["text_sha256"]):
            raise ValueError(f"pitch context changed its optimizer pair: {key}")
        if (transcript_digest(capture["tagged_text"]) != link["text_sha256"] or position < 1
                or sequence[position - 1:position + 2] != context["words"]):
            raise ValueError(f"native trajectory does not match the registered word context: {name}")
        if name not in trajectories:
            path = Path(pair["native_latent_file"])
            if path.name != f"{name}.safetensors":
                raise ValueError(f"native trajectory filename does not match the registered capture: {name}")
            audio = path.with_suffix(".wav")
            if (not capture["native_replay_exact"] or capture["replay_sha256"] != capture["waveform_sha256"]
                    or digest(audio) != capture["waveform_sha256"] or digest(path) != capture["latent_sha256"]):
                raise ValueError(f"expected a verified native trajectory and exact emitted baseline: {name}")
            trajectories[name] = {"path": str(path), "latent_sha256": capture["latent_sha256"],
                                  "waveform_sha256": capture["waveform_sha256"], "samples": capture["replay_samples"]}
        if (trajectories[name]["path"] != pair["native_latent_file"]
                or capture["latent_sha256"] != pair["native_latent_sha256"]
                or capture["latent_shape"][0] != pair["native_frames"]):
            raise ValueError(f"native frame source does not match the fitted example: {key}")
        windows = context["clocks"]["native"]
        if len(windows) != 3 or any(not 0 <= start < end <= capture["replay_samples"] / 24000 + 1e-8
                                    for start, end in windows):
            raise ValueError(f"native pitch windows exceed the emitted waveform: {key}")
        example = examples.setdefault(key, {"cohort": "train" if key in train else "validation", "style": link["style"],
                                            "script_sha256": link["text_sha256"], "trajectory": name, "contexts": {}})
        if position in example["contexts"]:
            raise ValueError(f"duplicate native pitch context: {key} word {position}")
        example["contexts"][position] = {"words": context["words"], "windows_s": windows,
                                         "native_st": context["pitch"]["native"]["relative_semitones"],
                                         "target_st": context["pitch"]["human_directed"]["relative_semitones"]}

    contexts, prompts = Counter(), Counter()
    for example in examples.values():
        contexts[example["cohort"]] += len(example["contexts"])
        prompts[example["cohort"]] += 1
    if sum(contexts.values()) != len(pitch["rows"]) or not all(contexts[name] for name in ("train", "validation")):
        raise ValueError("expected complete pitch context coverage in both optimizer cohorts")
    write_json(args.out, {
        "scope": "Original emitted stock PCM and native word clocks for pitch supervision inside the optimizer cohorts.",
        "source_sha256": digest(Path(__file__)), "sources": {name: getattr(args, name + "_sha256") for name in sources},
        "screened_contexts": pitch["contexts_registered"], "contexts": dict(contexts), "prompts": dict(prompts),
        "trajectories": trajectories, "examples": examples,
    })
    print(f"registered {len(trajectories)} exact trajectories across {sum(prompts.values())} optimizer examples", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("optimizer", "targets", "pitch", "stock"):
        cli.add_argument(f"--{name}", required=True, type=Path)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
