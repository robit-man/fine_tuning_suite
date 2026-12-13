"""Register native-clock phone targets from independently verified human speech."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from assemble_contextual_shared_fit import link, shared_base, write_corpus
from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_codec_alignment import duration_aligned_cursors
from safetensors.numpy import load_file, save_file
from score_contextual_shared_eval import pinned

from training_suite.training.sophon_voice.data import transcript_digest

CLOCKS = ("ctc", "whisper")


def human_targets(target, observed, lattice, phones):
    if observed["consensus"] != "target" or any(observed["clocks"][clock]["winner"] != "target" for clock in CLOCKS):
        raise ValueError(f"Human target lacks phone consensus for {target['id']}")
    rate, stride, field = (lattice[key] for key in ("rate", "stride", "field"))
    centers = (np.arange(len(phones)) * stride + (field - 1) / 2) / rate
    blank = int(lattice["blank"])
    if (phones.ndim != 2 or len(phones) == 0 or phones.shape[1] != len(lattice["vocabulary"])
            or not np.isfinite(phones).all() or np.any(phones < 0) or not np.allclose(phones.sum(axis=1), 1., atol=1e-4)):
        raise ValueError("The original speech must have a complete normalized phone lattice")
    positions, probabilities, strengths = [], [], []
    for region in target["edits"]:
        begin, end = region["human_interval_s"]
        if any(begin < observed["clocks"][clock]["interval_s"][0] or end > observed["clocks"][clock]["interval_s"][1]
               for clock in CLOCKS):
            raise ValueError("The target vowel exceeds one of the original word boundaries")
        available = np.flatnonzero((centers >= begin) & (centers < end))
        if not len(available):
            raise ValueError("Both clocks must locate at least one measured phone frame in a registered vowel")
        for native, human in zip(region["native_codes"], region["phone_aligned_codes"], strict=True):
            low, high = human * .04, (human + 1) * .04
            support = available[(centers[available] >= low) & (centers[available] < high)]
            if not len(support):
                middle = (low + high) / 2
                support = available[[int(np.argmin(abs(centers[available] - middle)))]]
            distribution = np.delete(phones[support].mean(axis=0), blank)
            mass = float(distribution.sum())
            if not 0 < mass <= 1.0001:
                raise ValueError("The registered target lacks positive speech probability")
            positions.append(native)
            probabilities.append(distribution / mass)
            strengths.append(min(1., mass))
    if not positions or sorted(set(positions)) != positions:
        raise ValueError("Phonetic training requires distinct native code targets")
    return {"positions": np.asarray(positions, dtype=np.int64), "probabilities": np.stack(probabilities),
            "weights": np.asarray(strengths, dtype=np.float32)}


def cohort(spec, verified, held_words, permitted_old, older_native):
    plan_path, native, human = (path.resolve() for path in spec)
    plan = pinned(plan_path, plan_path.with_suffix(".sha256"))
    if digest(plan_path) not in verified:
        raise ValueError("The phonetic loss and the target plan must cover the same registered training cohorts")
    waveforms = read_pinned(native / "summary.json", plan["native_summary_sha256"])
    indexed = {row["id"]: row for row in waveforms["rows"]}
    measurements = pinned(human / "acoustic-results.json", human / "acoustic-results.sha256")
    clips = pinned(human / "registration.json", human / "acoustic-capture.sha256")
    lattice = pinned(human / "phones/lattices.json", human / "acoustic-capture.sha256")
    if (measurements["pins"][str(human / "registration.json")] != digest(human / "registration.json")
            or lattice["registration_sha256"] != digest(human / "registration.json")
            or lattice["teacher_sha256"] != clips["teacher"]["sha256"]
            or plan["human_acoustics_sha256"] != digest(human / "acoustic-results.json")):
        raise ValueError("Human waveform, word clocks and phone measurements use different sources")
    observations = {row["case"]: row for row in measurements["observations"]}
    evidence = {row["case"]: row for row in lattice["rows"]}
    cases = {row["case"]: row for row in clips["cases"]}
    if native == older_native and {item["id"] for item in plan["rows"]} != permitted_old:
        raise ValueError("Earlier human supervision must stay within the frozen training partition")

    for target in plan["rows"]:
        if not target["edits"]:
            continue
        key, human_key = target["id"], target["human_case"]
        anchor, observed, clip, measured = indexed[key], observations[human_key], cases[human_key], evidence[human_key]
        posterior, frames = human / "phones" / f"{human_key}.safetensors", native / f"{key}.safetensors"
        text = anchor["tagged_text"]
        if (not anchor["native_replay_exact"] or anchor["waveform_sha256"] != target["source_pcm_sha256"]
                or digest(frames) != anchor["latent_sha256"] or digest(posterior) != measured["posterior_sha256"]
                or observed["audio_sha256"] != clip["sha256"] or measured["waveform_sha256"] != clip["sha256"]
                or any(target[field] != observed[field] or target[field] != clip[field] for field in ("focus", "role"))
                or transcript_digest(text) != transcript_digest(clip["text_normalized"])
                or held_words.intersection(words(text))):
            raise ValueError(f"Training scope, speaker transcript, or waveform provenance changed for {key}")
        values = human_targets(target, observed, lattice, load_file(posterior)["posterior"])
        codes, remainder = divmod(anchor["replay_samples"], 960)
        if remainder or values["positions"][-1] >= codes or len(values["positions"]) == codes:
            raise ValueError(f"Observed phonetic target exceeds its original time or has no protected positions for {key}")
        yield target, clip, anchor, frames, values, lattice["teacher_sha256"]


def run(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    readout = read_pinned(args.readout, args.readout_sha256)
    checkpoint = readout["conditional_checkpoint"]
    weights = args.readout.parent / "phone-loss.safetensors"
    if (not checkpoint or readout["conditional_loss"] != "calibrated-squared-error"
            or digest(weights) != checkpoint["sha256"]):
        raise ValueError("Training requires the calibrated conditional loss that passed its internal gates")
    verified = {entry["plan_sha256"] for entry in readout["sources"]}
    if {digest(plan) for plan, _, _ in args.cohort} != verified or len(args.cohort) != len(verified):
        raise ValueError("The full registered pronunciation training corpus is required")
    inputs = registration["inputs"]
    earlier = Path(inputs["contextual"]["path"]).parent / "latent"
    held_words = set(registration["held_words"])
    args.out.mkdir(mode=0o700)
    feature_dir = args.out / "phones"
    feature_dir.mkdir()
    rows, base = shared_base(inputs, args.out)
    chosen = []
    speakers = {row["pair"]["speaker"] for row in rows if row["pair"]["id"] in base["validation"]}
    for spec in args.cohort:
        for target, clip, anchor, frames, values, teacher in cohort(spec, verified, held_words, set(registration["partitions"]["train"]), earlier):
            key = target["id"]
            speaker = clip["speaker"]
            if teacher != readout["teacher_sha256"] or speaker in speakers or key in {*base["train"], *base["validation"], *chosen}:
                raise ValueError(f"Phonetic target duplicates another partition or changes phone teacher for {key}")
            file = f"{key}.safetensors"
            link(frames, anchor["latent_sha256"], args.out / file)
            feature_path = feature_dir / file
            save_file(values, str(feature_path))
            count = anchor["latent_shape"][0]
            pair = {"id": key, "speaker": speaker, "target_frames": count, "target_codes": anchor["replay_samples"] // 960,
                    "compiled_text_file": str(frames), "compiled_text_sha256": anchor["latent_sha256"],
                    "text_alignment": duration_aligned_cursors(anchor["text_alignment"], count, count),
                    "human_features": str(feature_path), "human_features_sha256": digest(feature_path),
                    "phone_targets": True, "focus": target["focus"], "role": target["role"]}
            rows.append({"pair": pair, "fitted_file": file, "fitted_sha256": anchor["latent_sha256"]})
            chosen.append(key)
            print(f"{len(chosen)} {key} verified native phonetic target", flush=True)
    if not chosen:
        raise ValueError("The pronunciation dataset contains no verified phone supervision")
    provenance = {"readout": {"path": str(args.readout.resolve()), "sha256": args.readout_sha256},
                  "weights": {"path": str(weights.resolve()), "sha256": checkpoint["sha256"]}, "plans": sorted(verified)}
    write_corpus(args, inputs, rows, {"train": base["train"] + chosen, "validation": base["validation"]},
                 phone_supervision=provenance)
    write_json(args.out / "provenance.json", {**provenance, "training_phone_ids": chosen,
                                             "reserved_words": sorted(held_words), "script_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for value in ("registration", "readout", "out"):
        parser.add_argument(f"--{value}", type=Path, required=True)
    for value in ("registration-sha256", "readout-sha256"):
        parser.add_argument(f"--{value}", required=True)
    parser.add_argument("--cohort", nargs=3, type=Path, action="append", required=True, metavar=("PLAN", "NATIVE", "HUMAN"))
    run(parser.parse_args())
