"""Check frozen phrase energy readouts on new original Talker captures."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np
import soundfile
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from compare_phrase_energy_readouts import active_energy_summary, paired_ci
from fit_talker_strength_readout import feature_summary
from native_delivery_pitch import load_engine
from probe_perceived_strength import relative_rms_spread, rms_frames
from score_native_delivery import capture_rows
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


STRENGTHS = ("50", "150")


def load_inputs(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    source = plan["optimizer"]
    optimizer = read_pinned(Path(source["path"]), source["sha256"])
    calibration = plan["calibration"]
    original = read_pinned(Path(calibration["path"]), calibration["sha256"])
    development = plan["development"]
    independent = read_pinned(Path(development["path"]), development["sha256"])
    frozen = plan["frozen_calibration"]
    fitted = read_pinned(Path(frozen["path"]), frozen["sha256"])
    if fitted["frozen_weights"]["sha256"] != plan["weights"]["sha256"]:
        raise ValueError("The confirmation weights must have been frozen before these captures")
    scripts = [row["text_sha256"] for item in plan["by_style"].values() for row in item["cases"].values()]
    used = {row["text_sha256"] for item in original["panels"].values() for row in item["cases"].values()}
    used.update(row["text_sha256"] for item in independent["by_style"].values() for row in item["links"].values())
    used.update(optimizer["links"][key]["text_sha256"] for key in optimizer["groups"]["validation"])
    if len(scripts) != 24 or len(set(scripts)) != len(scripts) or set(scripts) & used:
        raise ValueError("Confirmation must contain 24 new scripts outside both calibration and optimizer validation")
    members = set(optimizer["groups"]["train"])
    for style, item in plan["by_style"].items():
        for row in item["cases"].values():
            case = row["optimizer_case"]
            link = optimizer["links"][case]
            if case not in members or (style, row["text_sha256"]) != (link["style"], link["text_sha256"]):
                raise ValueError("A confirmation case does not bind an original training script and style")
    return plan


def mels(args):
    plan = load_inputs(args)
    audit_item = plan["native_audit"]
    audit = read_pinned(Path(audit_item["path"]), audit_item["sha256"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Energy confirmation requires the audited original Talker")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Mel observation requires the broker-scoped CUDA device")
    cap = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < cap <= 1:
        raise ValueError("The replay memory limit must fit the reserved GPU")
    torch.cuda.set_per_process_memory_fraction(cap)
    torch.manual_seed(plan["seed"])
    voice = audit["conditioning"]["sha256"]
    stock, stock_settings, stock_pins = capture_rows(args.captures, plan, "stock", voice)
    candidate, candidate_settings, candidate_pins = capture_rows(
        args.captures, plan, "candidate", voice, plan["fit"]["sha256"], plan["condition_sha256"], arms=STRENGTHS)
    if stock_settings != candidate_settings or len(stock) != 24 or len(candidate) != 48:
        raise ValueError("The confirmation needs all matched original Talker PCM captures")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    for index, ((style, case, arm), sample) in enumerate(sorted({**stock, **candidate}.items()), 1):
        path = args.out / f"{index:03d}.npy"
        np.save(path, replay_observed_mel(engine, core, sample, sample["path"]), allow_pickle=False)
        rows.append({"style": style, "case": case, "arm": arm, "mel": path.name, "mel_sha256": digest(path),
                     "waveform": str(sample["path"]), "waveform_sha256": sample["waveform_sha256"]})
        print(f"{index}/72 {style} {case} {arm} replayed byte-exact PCM", flush=True)
    write_json(args.out / "summary.json", {"registration_sha256": args.registration_sha256,
                                           "stock_capture_receipts": stock_pins, "candidate_capture_receipts": candidate_pins,
                                           "rows": rows})


def describe(row, root):
    path = root / row["mel"]
    audio = Path(row["waveform"])
    if path.name != row["mel"] or digest(path) != row["mel_sha256"] or digest(audio) != row["waveform_sha256"]:
        raise ValueError("Original PCM and replayed mel bytes must match the observation receipt")
    mel = np.load(path, allow_pickle=False)
    signal, rate = soundfile.read(audio, dtype="float32")
    if rate != 24000 or signal.shape != (mel.shape[1] * 480,):
        raise ValueError("Native mel and waveform clocks disagree")
    _, rms, peak, active = rms_frames(signal, rate)
    return (feature_summary(mel.T.reshape(mel.shape[1], 20, 4).mean(2)),
            active_energy_summary(torch.from_numpy(mel).double()).numpy(), relative_rms_spread(rms, peak, active))


def score(args):
    plan = load_inputs(args)
    receipt = read_pinned(args.mels, args.mels_sha256)
    weights = Path(plan["weights"]["path"])
    if receipt["registration_sha256"] != args.registration_sha256 or digest(weights) != plan["weights"]["sha256"]:
        raise ValueError("PCM observations and the frozen readouts must match the registration")
    with np.load(weights, allow_pickle=False) as source:
        coefficients = dict(source)
    observed = {(item["style"], item["case"], item["arm"]): describe(item, args.mels.parent) for item in receipt["rows"]}
    expected = {(style, case, arm) for style, group in plan["by_style"].items()
                for case in group["cases"] for arm in ("stock", *STRENGTHS)}
    if observed.keys() != expected or len(receipt["rows"]) != len(expected):
        raise ValueError("Every planned stock and directed waveform must be scored once")
    rows = []
    for style, group in plan["by_style"].items():
        for case, identity in group["cases"].items():
            base_stats, base_envelope, base_energy = observed[style, case, "stock"]
            for arm in STRENGTHS:
                stats, envelope, energy = observed[style, case, arm]
                delta = stats - base_stats
                prediction = {name: float((np.r_[delta, envelope - base_envelope] if name == "active_mel" else delta)
                                          @ parameters) for name, parameters in coefficients.items()}
                rows.append({"style": style, "case": case, "arm": arm, "script": identity["text_sha256"],
                             "observed_db": energy - base_energy, "predictions_db": prediction})
    scripts = np.array([row["script"] for row in rows])
    errors = {name: np.array([abs(row["predictions_db"][name] - row["observed_db"]) for row in rows])
              for name in coefficients}
    intervals = {name: paired_ci(errors["active_mel"], errors[name], scripts)
                 for name in ("optimizer_mel_terms", "refit_mel_only")}
    write_json(args.out, {"registration_sha256": args.registration_sha256, "mel_receipt_sha256": args.mels_sha256,
                          "waveforms": len(observed), "pairs": len(rows), "scripts": len(set(scripts)),
                          "mae_db": {name: float(values.mean()) for name, values in errors.items()},
                          "active_mel_difference_ci95_db": intervals,
                          "admit_gradient_check": all(interval[-1] < 0 for interval in intervals.values()), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    replay = commands.add_parser("mels")
    for name in ("captures", "model", "upstream"):
        replay.add_argument(f"--{name}", required=True, type=Path)
    replay.add_argument("--gpu", required=True)
    replay.add_argument("--memory-mib", required=True, type=int)
    result = commands.add_parser("score")
    result.add_argument("--mels", required=True, type=Path)
    result.add_argument("--mels-sha256", required=True)
    for command, handler in ((replay, mels), (result, score)):
        command.add_argument("--registration", required=True, type=Path)
        command.add_argument("--registration-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
        command.set_defaults(run=handler)
    args = cli.parse_args()
    args.run(args)
