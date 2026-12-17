"""Re-register provider-grade acoustic targets on the deterministic native decoder clock."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import parselmouth
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_joint_graded_controls import acoustic_words
from fit_laugh_excitation import load_mel


def load(path):
    return read_pinned(path, digest(path))


def run(args):
    previous = load(args.previous / "registration.json")
    archive = load(args.archive / "summary.json")
    repeat = load(args.repeat / "registration.json")
    original_root = {idx: row["root"] for idx, row in repeat["archives"].items()}
    raw_capture = load(args.frame / "render/capture/summary.json")
    controls = load(args.joint / "joint-candidate.json")
    gate = load(args.frame / "gate.json")
    if (digest(args.joint / "joint-candidate.json") != previous["controls_sha256"]
            or digest(args.frame / "gate.json") != previous["gate_sha256"]
            or digest(args.frame / "render/capture/summary.json") != previous["capture_sha256"]):
        raise ValueError("Prior registered provider endpoints or acoustic feature policy changed")
    sys.path.insert(0, str(args.frame))
    from frame_features import verify_prefix

    roots, mels, clocks = {}, {}, {}
    for entry in archive["archives"]:
        source = Path(entry["root"])
        old = original_root[entry["archive"]]
        roots[old] = source
        mels[old] = {row["id"]: row for row in load(source / "mels/summary.json")["rows"]}
        clocks[old] = verified_word_clocks(source / "clock", word_catalog(source / "clock"))
    old_targets = {row["id"]: row for row in raw_capture["rows"]}
    (args.out / "features").mkdir(parents=True, mode=0o700)
    styles, result, missing = previous["styles"], [], []
    for row in previous["rows"]:
        old, name = row["native_capture"], row["native_id"]
        source = roots[old]
        mel_row = mels[old][name]
        waveform = source / "capture" / f"{name}.wav"
        pin = digest(waveform)
        if pin != mel_row["waveform_sha256"]:
            raise ValueError("Causal native mel and PCM provenance disagree")
        mel = load_mel(source, mel_row)
        samples, rate = soundfile.read(waveform, dtype="float32")
        if rate != 24000 or len(samples) != mel.shape[-1] * 480:
            raise ValueError("Causal provider registration changed the native sample clock")
        centers = (np.arange(mel.shape[-1]) + .5) * .02
        speech = parselmouth.Sound(samples, sampling_frequency=rate)
        tracks = []
        for pitch in (speech.to_pitch_ac(time_step=.01, pitch_floor=55., pitch_ceiling=700.),
                      speech.to_pitch_cc(time_step=.01, pitch_floor=55., pitch_ceiling=700.)):
            time = pitch.xs()
            closest = np.abs(time[None] - centers[:, None]).argmin(1)
            tracks.append(np.where(np.abs(time[closest] - centers) <= .011, pitch.selected_array["frequency"][closest], 0.))
        a, b = tracks
        voiced = (a > 0.) & (b > 0.) & (np.abs(12 * np.log2(np.maximum(a, 55.) / np.maximum(b, 55.))) <= .8)
        anchors = clocks[old][name][1]
        case = old_targets[row["id"]]
        target = case["targets"]
        if case["text"] != row["text"] or case["text_sha256"] != row["family"] or case["style"] != row["style"]:
            raise ValueError("Provider target family changed")
        measured = acoustic_words({"file": waveform.name, "sha256": pin}, waveform.parent,
                                  {i: span for i, span in anchors.items() if str(i) in target})
        observations = []
        for index, value in target.items():
            i = int(index)
            if i not in anchors or i not in measured:
                missing.append({"id": row["id"], "word": i, "reason": "No independent causal word acoustic anchor"})
                continue
            span = anchors[i]
            valid = np.flatnonzero((centers >= span["start_s"]) & (centers < span["end_s"]) & voiced)
            if len(valid) < 2:
                missing.append({"id": row["id"], "word": i, "reason": "Fewer than two independent voiced frames"})
                continue
            desired = np.asarray(value, dtype=float)
            if desired.shape != (4, 2) or not np.isfinite(desired).all():
                raise ValueError("Unexpected frozen provider grade targets")
            observations.append({"index": i, "start_s": span["start_s"], "end_s": span["end_s"],
                                 "voiced_indices": valid.tolist(), "stock_pitch_st": float(measured[i][0]),
                                 "target_pitch_st": desired[0].tolist(), "target_hnr_db": desired[1].tolist()})
        features = {}
        for grade, strength in (("light", .5), ("strong", 1.)):
            amount = controls["commands"][row["style"]][grade]
            base = verify_prefix(mel, amount, controls["policy"], gate)
            cue = np.zeros(len(styles), dtype=np.float32)
            cue[styles.index(row["style"])] = 1.
            explicit = np.broadcast_to(np.r_[cue, np.float32(strength)], (len(base), len(styles) + 1))
            features[grade] = np.column_stack((base, explicit)).astype(np.float32)
        path = args.out / "features" / f'{row["id"]}.npz'
        np.savez(path, **features, voiced=voiced)
        result.append({**row, "source": str(waveform), "source_sha256": pin, "clock_root": str(source / "clock"),
                       "clock_id": name, "clock_pin": digest(source / "clock/clock-evidence.sha256"),
                       "native_capture": str(source), "mel_sha256": mel_row["mel_sha256"], "features": str(path),
                       "features_sha256": digest(path), "frames": mel.shape[-1], "observations": observations,
                       "registered_targets": len(target)})
        print(f'register {len(result)}/{len(previous["rows"])} {row["id"]} {len(observations)}', flush=True)
    groups = defaultdict(list)
    for row in result:
        groups[row["partition"]].append(row)
    summary = {}
    for partition, group in groups.items():
        observations = [observation for row in group for observation in row["observations"]]
        summary[partition] = {"cases": len(group), "families": len({row["family"] for row in group}),
                              "registered_words": sum(row["registered_targets"] for row in group), "admitted_words": len(observations),
                              "grade_cells": 2 * len(observations),
                              "out_of_range_cells": sum(abs(value) > 8. for row in observations for value in row["target_pitch_st"])}
    write_json(args.out / "registration.json", {**previous, "scope": "Same frozen provider light/strong grade endpoints and script partitions, new actual deterministic causal native PCM, independent word/voicing timing and causal mel features.",
               "previous_registration_sha256": digest(args.previous / "registration.json"),
               "causal_archive_sha256": digest(args.archive / "mel-evidence.sha256"), "rows": result, "missing": missing, "summary": summary})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("previous", "archive", "repeat", "frame", "joint", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(parser.parse_args())
