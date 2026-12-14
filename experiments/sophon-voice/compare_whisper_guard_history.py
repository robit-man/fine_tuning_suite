"""Fit causal voicing histories on three matched Talker conditioning banks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import frame_context
from fit_whisper_voicing_guard import MEL_HOP, fit_view, stock_labels, voicing_counts
from probe_native_whisper_excitation import RATE, read_audio
from training_suite.training.sophon_voice.data import transcript_digest
from whisper_guard_features import HISTORY_FRAMES, band_texture, with_history


def load_bank(bank, registry, reference):
    stock_file, mel_file = (Path(bank[key]["path"]) for key in ("stock", "mels"))
    stock_pin, mel_pin = (bank[key]["sha256"] for key in ("stock", "mels"))
    source = read_pinned(stock_file.with_name("source.json"), bank["stock_source_sha256"])
    stock, mels = read_pinned(stock_file, stock_pin), read_pinned(mel_file, mel_pin)
    if (source["voice_sha256"] != bank["voice_sha256"] or mels["stock_sha256"] != stock_pin
            or mels["sample_rate_hz"] != RATE or mels["mel_hop_samples"] != MEL_HOP
            or stock["completed"] != stock["replay_exact"] or stock["completed"] != registry["scripts"]):
        raise ValueError("Use the exact registered stock speech and native mel clock")
    takes = stock["rows"]
    scripts = [(row["id"], row["language"], transcript_digest(row["tagged_text"])) for row in takes]
    hashes = {item[2] for item in scripts}
    if (len(hashes) != registry["scripts"] or hashes.intersection(registry["excluded_script_sha256"])
            or (reference is not None and scripts != reference)):
        raise ValueError("Use identical fitting scripts and keep the opened and held scripts outside this fit")
    return scripts, stock_file, mel_file, zip(takes, mels["rows"], strict=True)


def native_examples(registry):
    reference, used = None, set(registry["reserved_voices"])
    names = [bank["name"] for bank in registry["conditioning_banks"]]
    if len(names) < 3 or len(set(names)) != len(names):
        raise ValueError("The omitted-voice fit requires at least three distinct conditioning banks")
    for bank in registry["conditioning_banks"]:
        name, voice = bank["name"], bank["voice_sha256"]
        if voice in used:
            raise ValueError("Use distinct conditioning voices outside the held panels")
        used.add(voice)
        reference, stock_file, mel_file, takes = load_bank(bank, registry, reference)
        for group, (take, mel) in enumerate(takes):
            path = mel_file.parent / mel["file"]
            if (mel["id"] != take["id"] or mel["waveform_sha256"] != take["waveform_sha256"]
                    or digest(path) != mel["sha256"]):
                raise ValueError(f"Changed native mel for {name}/{take['id']}")
            matrix = np.load(path, allow_pickle=False).T
            pcm = read_audio(stock_file.parent / f"{take['id']}.wav", take["waveform_sha256"])
            if matrix.shape != (len(pcm) // MEL_HOP, 80) or len(pcm) % MEL_HOP:
                raise ValueError(f"PCM and mel frame counts differ for {name}/{take['id']}")
            truth, active = stock_labels(pcm, len(matrix))
            # Match the reduction order of the established active-row projection.
            context = np.ascontiguousarray(frame_context(matrix))
            levels = np.ascontiguousarray(matrix).mean(axis=1)
            yield name, group, context, levels, truth, active
            print(f"{group + 1}/{len(reference)} native stock labels for {name}", flush=True)


def samples(registry):
    features = {frames: [] for frames in (0, *HISTORY_FRAMES)}
    labels, groups, voices, stable = [], [], [], []
    for name, group, context, _, truth, active in native_examples(registry):
        texture = band_texture(context)
        features[0].append(texture[active])
        for frames in HISTORY_FRAMES:
            contextual, _ = with_history(texture, frames)
            features[frames].append(contextual[active])
        same = np.r_[False, active[1:] & active[:-1] & (truth[1:] == truth[:-1])]
        stable.append(same[active])
        labels.append(truth[active])
        groups.append(np.full(np.count_nonzero(active), group))
        voices.append(np.full(np.count_nonzero(active), name))
    banks = {frames: np.concatenate(rows) for frames, rows in features.items()}
    return banks, *(np.concatenate(records) for records in (labels, groups, voices, stable))


def measure(features, labels, groups, voices, stable):
    within, gate = fit_view(features, labels, groups, voices)
    omitted = {}
    for name in np.unique(voices):
        test = voices == name
        _, source = fit_view(features[~test], labels[~test], groups[~test], voices[~test])
        scores = np.einsum("fi,i->f", features[test], source["coef"], dtype=np.float64) + source["intercept"]
        retained = scores >= source["threshold"]
        counts = voicing_counts(labels[test], retained)
        same = stable[test]
        transitions = np.r_[False, retained[1:] != retained[:-1]]
        omitted[str(name)] = {
            **counts, "stable_label_pairs": int(same.sum()), "guard_changes": int((same & transitions).sum()),
            "voiced_recall": counts["voiced_retained"] / counts["voiced_frames"],
            "unvoiced_protection": counts["unvoiced_protected"] / counts["unvoiced_frames"],
        }
    return {
        "within": within, "omitted": omitted, "gate": gate,
        "worst_voiced_recall": min(row["voiced_recall"] for row in omitted.values()),
        "worst_unvoiced_protection": min(row["unvoiced_protection"] for row in omitted.values()),
        "stable_guard_change_rate": sum(row["guard_changes"] for row in omitted.values())
        / sum(row["stable_label_pairs"] for row in omitted.values()),
    }


def compare(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    banks, *labels = samples(registry)
    results = {}
    for frames, features in banks.items():
        print(f"Fit and measure {frames} previous mel frames", flush=True)
        results[frames] = measure(features, *labels)
        print(f"Completed {frames} previous mel frames", flush=True)
    control = results[0]
    retained = [frames for frames in HISTORY_FRAMES
                if results[frames]["worst_voiced_recall"] >= control["worst_voiced_recall"]
                and results[frames]["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                and results[frames]["stable_guard_change_rate"] < control["stable_guard_change_rate"]]
    selected = min(retained, key=lambda frames: (results[frames]["stable_guard_change_rate"], frames), default=None)
    write_json(args.out, {
        "scope": "Fitting records only. Each omitted conditioning voice is absent from training and threshold calibration.",
        "registration_sha256": args.registration_sha256, "source_sha256": digest(Path(__file__)),
        "scripts": registry["scripts"], "analysis_frames": len(labels[0]), "mel_frame_ms": 20,
        "candidate_history_frames": selected,
        "selection": "At least the control's worst-voice recall and unvoiced protection, fewer guard changes in constant-label active spans.",
        "results": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--registration", type=Path, required=True)
    cli.add_argument("--registration-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    compare(cli.parse_args())
