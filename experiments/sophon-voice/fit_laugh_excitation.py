"""Fit continuous pitch and noise controls to measured native waveform responses."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import gc
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_word_laugh_spectrum import feature_grid, interior, weights_for
from native_hift_excitation import render, smooth_frames
from package_expression_returns import word_voice
from training_suite.training.sophon_voice.latent_targets import _wav


@dataclass
class Take:
    pair: dict
    mel: torch.Tensor
    capture: dict
    design: np.ndarray
    activity: np.ndarray
    labels: list


def load_mel(root, capture):
    file = root / "mels" / (capture["id"] + ".npy")
    if digest(file) != capture["mel_sha256"]:
        raise ValueError(f"Archived mel checksum changed for {capture['id']}")
    mel = np.load(file, allow_pickle=False)
    if list(mel.shape) != capture["mel_shape"] or not np.isfinite(mel).all():
        raise ValueError(f"Invalid native mel for {capture['id']}")
    return mel


def targets(row):
    return np.asarray([
        row["human"][key] - row["native"][key] for key in ("pitch_delta_st", "periodicity_delta_db")
    ])


def measurements(pcm, labels):
    results = {}
    for label in labels:
        value = word_voice(pcm, label["intervals"]["native-directed"])
        if value is not None:
            results[label["index"]] = np.array([
                12 * np.log2(value["median_f0_hz"]), value["hnr_median_db"],
            ])
    return results


def output_take(engine, hift, take, change, strength, path):
    from audit_voiced_grain import inventory

    pcm, joins = render(
        engine, hift, take.mel, take.capture["vocoder_batches"], change, strength=strength
    )
    if len(pcm) != 2 * take.capture["pcm_samples"]:
        raise ValueError("Excitation replay lost native PCM samples")
    _wav(path, pcm)
    checksum = digest(path)
    if strength == 0 and checksum != take.capture["waveform_sha256"]:
        raise ValueError(f"Zero excitation control changed original PCM on {path.name}")
    result = {
        "waveform_sha256": checksum, "samples": len(pcm) // 2, "boundary_samples": joins,
    }
    return result, measurements(inventory(path, checksum), take.labels)


def probe(engine, hift, takes, root, policy):
    path = root / "calibration"
    path.mkdir(mode=0o700)
    pitch, noise = policy["probe"]
    controls = {
        "zero": ((0., 0.), 0.),
        "pitch-up": ((pitch, 0.), 1.),
        "pitch-down": ((-pitch, 0.), 1.),
        "noise-up": ((0., noise), 1.),
        "noise-down": ((0., -noise), 1.),
    }
    examples, manifest = [], []
    for number, take in enumerate(takes, 1):
        answers = {}
        for arm, (command, strength) in controls.items():
            change = take.activity[:, None] * np.asarray(command)
            wave = path / f'{take.pair["id"]}-{arm}.wav'
            receipt, answers[arm] = output_take(engine, hift, take, change, strength, wave)
            manifest.append({"id": take.pair["id"], "arm": arm, "file": wave.name, **receipt})
        admitted = 0
        for item in take.labels:
            idx = item["index"]
            active = interior(item["intervals"]["native-directed"], len(take.design)) * take.activity
            if not active.any() or any(idx not in scored for scored in answers.values()):
                continue
            design = np.average(take.design, axis=0, weights=active)
            jacobian = np.column_stack([
                (answers["pitch-up"][idx] - answers["pitch-down"][idx]) / (2 * pitch),
                (answers["noise-up"][idx] - answers["noise-down"][idx]) / (2 * noise),
            ])
            examples.append({
                "speaker": item["speaker"], "script": item["script"], "index": idx,
                "design": design.tolist(), "jacobian": jacobian.tolist(), "target": targets(item).tolist(),
            })
            admitted += 1
        print(f"probe {number}/{len(takes)} {take.pair['id']} {admitted}/{len(take.labels)} supported", flush=True)
    write_json(path / "summary.json", {"takes": manifest, "rows": examples})
    return examples


def train(rows, ridge):
    actors = [row["speaker"] for row in rows]
    if len(set(actors)) < 2:
        raise ValueError("Response calibration must cover both training actors")
    weight = weights_for(actors, [row["script"] for row in rows])
    design = np.asarray([row["design"] for row in rows])
    jacobian = np.asarray([row["jacobian"] for row in rows])
    target = np.asarray([row["target"] for row in rows])
    scale = np.maximum(np.median(abs(target), axis=0), 1.)
    # Each observed output is the word's 2x2 measured waveform sensitivity
    # multiplied by the two predicted actions for this text-independent state.
    system = np.einsum("nob,nf->nofb", jacobian / scale[None, :, None], design)
    x = (system * np.sqrt(weight[:, None, None, None])).reshape(-1, design.shape[1] * 2)
    y = (target / scale * np.sqrt(weight[:, None])).reshape(-1)
    solved = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * ridge, x.T @ y)
    return solved.reshape(-1, 2)


def predict(design, activity, coefficients, bounds):
    frame = design @ coefficients
    return activity[:, None] * np.clip(frame, -np.asarray(bounds), bounds)


def compare(engine, hift, takes, root, weights, bounds, *, render_arm=None, ablation_label="pitch-only"):
    path = root / "held" / "audio"
    path.mkdir(parents=True, mode=0o700)
    results, comparisons = [], []
    for take in takes:
        learned = predict(take.design, take.activity, weights, bounds)
        ablation = learned.copy()
        ablation[:, 1] = 0.
        choices = (
            ("zero", learned, 0.), ("half", learned, .5), ("full", learned, 1.),
            (ablation_label, ablation, 1.),
        )
        measured = {}
        joins = None
        for arm, delta, strength in choices:
            name = take.pair["id"] + "-" + arm
            file = path / (name + ".wav")
            if render_arm is None:
                receipt, measured[arm] = output_take(engine, hift, take, delta, strength, file)
            else:
                receipt, measured[arm] = render_arm(take, delta, strength, file, arm)
            if joins is None:
                joins = receipt["boundary_samples"]
            elif joins != receipt["boundary_samples"]:
                raise ValueError("Changed native PCM packet locations")
            results.append({
                "id": name, "script": take.pair["id"], "arm": arm, "text": take.pair["text"],
                "file": str(file.relative_to(path.parent)), **receipt,
            })
            print(f"held {len(results)}/{len(takes) * len(choices)} {name}", flush=True)
        zero = measured["zero"]
        for row in take.labels:
            idx = row["index"]
            if idx not in zero:
                raise ValueError("A held stock word no longer matches the original voiced scope")
            goal = zero[idx] + targets(row)
            comparison = {"id": take.pair["id"], "index": idx, "speaker": row["speaker"], "target": goal.tolist()}
            for arm, values in measured.items():
                if idx in values:
                    comparison[arm] = {"result": values[idx].tolist(), "absolute_error": abs(values[idx] - goal).tolist()}
                else:
                    comparison[arm] = None
            comparisons.append(comparison)
    return results, comparisons


def make_takes(root, captures, pairs, labels, floor, split):
    selected = defaultdict(list)
    for row in labels["rows"][split]:
        selected[row["script"]].append(row)
    result = []
    for pair in pairs:
        if pair["split"] != split or (split == "train" and not selected[pair["id"]]):
            continue
        capture = captures[pair["native"]["directed"]]
        mel = load_mel(root, capture)
        design, activity = feature_grid(mel, floor)
        result.append(Take(
            pair, torch.from_numpy(mel).cuda()[None], capture, smooth_frames(design), activity, selected[pair["id"]],
        ))
    return result


def run(args):
    root = args.root
    plan = read_pinned(root / "excitation-plan.json", args.plan_sha256)
    pins = read_pinned(root / "fit-pins.json", plan["pins_sha256"])
    labels = read_pinned(root / "word-dynamics/labels.json", plan["dynamics_sha256"])
    if labels["pins_sha256"] != plan["pins_sha256"]:
        raise ValueError("Excitation targets must use the archived two-clock recording scope")
    recordings = read_pinned(root / "plan.json", pins["plan"])
    for field in ("speaker", "text"):
        train_values = {p[field] for p in recordings["rows"] if p["split"] == "train"}
        dev_values = {p[field] for p in recordings["rows"] if p["split"] == "dev"}
        if not train_values or not dev_values or train_values & dev_values:
            raise ValueError(f"Held excitation samples share {field} with training")
    archive = read_pinned(root / "mels/summary.json", pins["mels"])
    identity = read_pinned(root / "capture/source.json", archive["capture_source_sha256"])
    captures = {row["id"]: row for row in archive["rows"]}
    reference = read_pinned(args.level_reference, plan["level_reference_sha256"])
    floor = reference["native_log_amplitude_floor"]
    engine, core = load_audited_engine(args, identity)
    hift = core.hift
    del core
    gc.collect()
    torch.cuda.empty_cache()
    write_json(root / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    training = make_takes(root, captures, recordings["rows"], labels, floor, "train")
    calibration = probe(engine, hift, training, root, plan)
    coefficients = train(calibration, plan["ridge"])
    weights = root / "weights.json"
    write_json(weights, {
        "schema": "phosphor-native-laugh-excitation-v1", "plan_sha256": args.plan_sha256,
        "code_sha256": digest(Path(__file__)), "pins_sha256": plan["pins_sha256"],
        "training_scripts": len(training), "training_words": len(calibration),
        "activity_floor": floor, "bounds": plan["bounds"], "coefficients": coefficients.tolist(),
        "calibration_sha256": digest(root / "calibration/summary.json"),
    })
    held = make_takes(root, captures, recordings["rows"], labels, floor, "dev")
    print("held validation started", flush=True)
    replays, measurements_by_word = compare(engine, hift, held, root, coefficients, plan["bounds"])
    pin = digest(weights)
    write_json(root / "held" / "summary.json", {
        "scope": "Archived native HiFT schedule and Mel input with learned pitch and harmonic excitation",
        "weights_sha256": pin, "pins_sha256": plan["pins_sha256"], "rows": replays,
    })
    write_json(root / "held" / "dynamics.json", {
        "weights_sha256": pin, "plan_sha256": args.plan_sha256, "rows": measurements_by_word,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream", "level-reference"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    run(parser.parse_args())
