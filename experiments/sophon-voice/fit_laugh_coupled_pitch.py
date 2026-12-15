"""Fit coupled mel-detail pitch and native excitation on independent speakers."""

from argparse import ArgumentParser
from dataclasses import replace
import gc
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_laugh_excitation import compare, make_takes, measurements, output_take, train


def mel_centers(bands):
    """Slaney filter centers for the native 24 kHz mel frontend."""
    spacing = 200. / 3.
    transition = 1000.
    transition_mel = transition / spacing
    log_step = np.log(6.4) / 27.
    last = transition_mel + np.log(12000. / transition) / log_step
    mel = np.linspace(0., last, bands + 2)[1:-1]
    return np.where(mel < transition_mel, mel * spacing, transition * np.exp(log_step * (mel - transition_mel)))


def shift_detail(mel, action, policy):
    """Move bounded low-frequency detail while preserving the broad envelope."""
    if not action.any():
        return mel
    original = mel[0].float().cpu().numpy()
    centers = mel_centers(original.shape[0])
    smooth = F.avg_pool1d(F.pad(mel.transpose(1, 2), (3, 3), mode="replicate"), 7, stride=1)
    detail = original - smooth[0].T.cpu().numpy()
    below, above = policy["low_frequency_flat_hz"], policy["low_frequency_cutoff_hz"]
    blend = np.clip((above - centers) / (above - below), 0., 1.)
    limit = policy["maximum_mel_shift_db"] * np.log(10) / 20
    moved = np.empty_like(original)
    for index, pitch in enumerate(action):
        where = centers * np.exp2(-pitch / 12.)
        warped = np.interp(where, centers, detail[:, index])
        moved[:, index] = original[:, index] + blend * np.clip(warped - detail[:, index], -limit, limit)
    if not np.isfinite(moved).all():
        raise ValueError("Nonfinite pitch-shifted mel")
    return torch.from_numpy(moved).to(mel)[None]


def coupled_output(engine, hift, take, delta, strength, file, arm, policy):
    mel = shift_detail(take.mel, delta[:, 0] * strength, policy)
    excitation = np.zeros_like(delta) if arm == "mel-only" else delta
    return output_take(engine, hift, replace(take, mel=mel), excitation, strength, file)


def calibrate(engine, hift, takes, previous, probes, source, root, policy):
    from audit_voiced_grain import inventory

    new_audio = root / "calibration" / "audio"
    new_audio.mkdir(parents=True, mode=0o700)
    cached = {(row["id"], row["arm"]): row for row in probes["audio"] if row["arm"].startswith("joint-")}
    cached_by_script = {script for script, _ in cached}
    source_rows = {(row["script"], row["index"]): row for row in previous["rows"]}
    admitted = []
    reused = generated = 0
    provenance = []
    for index, take in enumerate(takes, 1):
        answers = {}
        name = take.pair["id"]
        step = policy["probe_semitones"]
        for arm, command in (("joint-up", step), ("joint-down", -step)):
            if name in cached_by_script:
                item = cached[name, arm]
                path = source / "coupling" / "audio" / item["file"]
                answers[arm] = measurements(inventory(path, item["waveform_sha256"]), take.labels)
                checksum = item["waveform_sha256"]
                reused += 1
            else:
                path = new_audio / f"{name}-{arm}.wav"
                delta = take.activity[:, None] * np.asarray([command, 0.])
                receipt, answers[arm] = coupled_output(engine, hift, take, delta, 1., path, arm, policy)
                checksum = receipt["waveform_sha256"]
                generated += 1
            provenance.append({"id": name, "arm": arm, "waveform_sha256": checksum, "file": str(path)})
        for target in take.labels:
            number = target["index"]
            key = name, number
            if key not in source_rows or any(number not in values for values in answers.values()):
                continue
            row = dict(source_rows[key])
            jacobian = np.asarray(row["jacobian"])
            jacobian[:, 0] = (answers["joint-up"][number] - answers["joint-down"][number]) / (2 * step)
            row["jacobian"] = jacobian.tolist()
            admitted.append(row)
        print(f"probe {index}/{len(takes)} {name}; {reused} reused and {generated} new", flush=True)
    write_json(root / "calibration" / "summary.json", {
        "reused_joint_waveforms": reused, "generated_joint_waveforms": generated,
        "source_noise_waveforms": sum(row["arm"].startswith("noise-") for row in previous["takes"]),
        "rows": admitted, "pitch_probes": provenance,
    })
    return admitted


def run(args):
    root = args.root
    plan = read_pinned(root / "coupled-fit-plan.json", args.plan_sha256)
    source = Path(plan["source"])
    prior = read_pinned(source / "excitation-plan.json", plan["excitation_sha256"])
    probe = read_pinned(source / "coupling-plan.json", plan["coupling_sha256"])
    previous = read_pinned(source / "calibration/summary.json", plan["response_sha256"])
    pinned_experiment = read_pinned(source / "coupling/summary.json", plan["coupled_probe_sha256"])
    if (
        pinned_experiment["plan_sha256"] != plan["coupling_sha256"]
        or probe["pins"]["calibration"] != plan["response_sha256"]
        or prior["pins_sha256"] != plan["pins_sha256"]
    ):
        raise ValueError("Coupled fitting requires the exact earlier excitation and pitch probes")
    pins = read_pinned(root / "fit-pins.json", plan["pins_sha256"])
    labels = read_pinned(root / "word-dynamics/labels.json", prior["dynamics_sha256"])
    if labels["pins_sha256"] != plan["pins_sha256"]:
        raise ValueError("Word dynamics came from another recording registration")
    recordings = read_pinned(root / "plan.json", pins["plan"])
    verified_mels = read_pinned(root / "mels/summary.json", pins["mels"])
    identity = read_pinned(root / "capture/source.json", verified_mels["capture_source_sha256"])
    captures = {row["id"]: row for row in verified_mels["rows"]}
    original = read_pinned(source / "weights.json", plan["weights_sha256"])
    if original["plan_sha256"] != plan["excitation_sha256"]:
        raise ValueError("Original excitation checkpoint and plan differ")
    engine, core = load_audited_engine(args, identity)
    hift = core.hift
    del core
    gc.collect()
    torch.cuda.empty_cache()
    write_json(root / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})

    floor = original["activity_floor"]
    train_takes = make_takes(root, captures, recordings["rows"], labels, floor, "train")
    dev_takes = make_takes(root, captures, recordings["rows"], labels, floor, "dev")
    for name in ("speaker", "text"):
        if {t.pair[name] for t in train_takes} & {t.pair[name] for t in dev_takes}:
            raise ValueError(f"Training and held control share {name}")
    examples = calibrate(engine, hift, train_takes, previous, pinned_experiment, source, root, probe)
    coefficients = train(examples, plan["ridge"])
    weights = root / "weights.json"
    write_json(weights, {
        "schema": "phosphor-laugh-coupled-pitch-v1", "source_sha256": digest(Path(__file__)),
        "plan_sha256": args.plan_sha256, "pins_sha256": plan["pins_sha256"],
        "training_words": len(examples), "training_scripts": len(train_takes), "activity_floor": floor,
        "bounds": plan["bounds"], "coefficients": coefficients.tolist(),
        "calibration_sha256": digest(root / "calibration" / "summary.json"),
    })

    def render_arm(take, delta, strength, file, arm):
        return coupled_output(engine, hift, take, delta, strength, file, arm, probe)

    print("held validation started", flush=True)
    replays, dynamics = compare(
        engine, hift, dev_takes, root, coefficients, plan["bounds"], render_arm=render_arm, ablation_label="mel-only",
    )
    pin = digest(weights)
    write_json(root / "held" / "summary.json", {
        "scope": "Original HiFT PCM with joint mel detail and source pitch control",
        "weights_sha256": pin, "pins_sha256": plan["pins_sha256"], "rows": replays,
    })
    write_json(root / "held" / "dynamics.json", {
        "weights_sha256": pin, "plan_sha256": args.plan_sha256, "rows": dynamics,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("root", "audit", "model", "upstream"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    for argument in ("plan-sha256", "gpu"):
        parser.add_argument(f"--{argument}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    run(parser.parse_args())
