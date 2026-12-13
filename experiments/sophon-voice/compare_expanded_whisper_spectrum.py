"""Fit and test a speech-preserving whisper residual in the original HiFT vocoder."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_vocoder_energy import load_model
from fit_native_whisper_spectrum import SpectralStreamState, apply_adapter, fit_adapter, input_file, source_mel
from probe_native_whisper_excitation import active_voicing, read_audio, render_original, wav
from training_suite.evals.transcription import word_error_rate


ARMS = ("neutral", "full", "smooth")


def smooth_spectral_weights(weights, sigma):
    """Project the residual toward a broad envelope on the mel frequency axis."""
    return {name: gaussian_filter1d(value, sigma, axis=0, mode="reflect") for name, value in weights.items()}


def fit(args, plan):
    train = read_pinned(args.cohort, args.cohort_sha256)
    rows = {row["id"]: row for row in train["rows"]}
    speakers = Counter(row["actor"] for row in rows.values())
    if train["split"] != "train" or set(speakers) != set(plan["training_actors"]) or min(speakers.values()) < 3:
        raise ValueError("The expanded fit requires coverage in both registered training actors")
    torch.set_num_threads(2)
    weights, diagnostic = fit_adapter(rows, rows, rows, plan["alpha"], balance_actors=True)
    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "spectral-residual.npz"
    np.savez(checkpoint, **weights)
    write_json(args.out / "fit.json", {"plan_sha256": args.plan_sha256, "train_sha256": args.cohort_sha256,
                                       "training_speakers": speakers,
                                       "training_scripts": sorted({row["text_sha256"] for row in rows.values()}),
                                       "weights_sha256": digest(checkpoint), "diagnostic": diagnostic})


def render(args, plan):
    fit_receipt = read_pinned(args.fit / "fit.json", args.fit_sha256)
    transfer = read_pinned(args.cohort, args.cohort_sha256)
    actors = {row["actor"] for row in transfer["rows"]}
    scripts = {row["text_sha256"] for row in transfer["rows"]}
    checkpoint = args.fit / "spectral-residual.npz"
    if (fit_receipt["plan_sha256"] != args.plan_sha256 or digest(checkpoint) != fit_receipt["weights_sha256"]
            or transfer["split"] != "dev" or actors != set(plan["transfer_actors"])
            or scripts.intersection(fit_receipt["training_scripts"]) or actors.intersection(fit_receipt["training_speakers"])):
        raise ValueError("Transfer must use the sealed fit and registered actor- and script-disjoint source recordings")
    with np.load(checkpoint, allow_pickle=False) as arrays:
        weights = {name: arrays[name] for name in ("coef", "bias")}
    smooth = smooth_spectral_weights(weights, plan["smoothing_mel_bins"])
    vocoder = input_file(plan["vocoder"])
    audit = input_file(plan["native_audit"])
    torch.set_num_threads(2)
    model, excitation = load_model(Path(vocoder["upstream"]), audit, Path(vocoder["weights"]), vocoder["phase_seed"])
    args.out.mkdir(mode=0o700)
    rows, ctc, whisper = [], [], []
    with torch.inference_mode():
        for index, row in enumerate(transfer["rows"]):
            source = row["neutral"]
            text, case = row["text"], row["id"]
            human_voicing = [active_voicing(read_audio(row[role]["file"], row[role]["sha256"]))["active_fraction_voiced"]
                             for role in ("neutral", "directed")]
            mel = torch.from_numpy(source_mel(source["file"], source["sha256"]).T.copy())
            variants = {arm: apply_adapter(mel, values, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                                           strength=plan["strength"], causal_floor=plan["activity_floor_log_mel"],
                                           state=SpectralStreamState() if args.deterministic_packets else None)
                        for arm, values in (("full", weights), ("smooth", smooth))}
            versions = {"neutral": mel, **variants}
            for arm in ARMS:
                pcm = render_original(model, excitation, versions[arm], vocoder["phase_seed"] + index)
                identifier = f"{case}-{arm}"
                path = args.out / f"{identifier}.wav"
                signal = wav(path, pcm.numpy())
                checksum = digest(path)
                rows.append({"id": identifier, "case": case, "speaker": row["actor"], "arm": arm,
                             "sha256": checksum, "text": text, "human_delta": human_voicing[1] - human_voicing[0],
                             "source_audio_sha256": source["sha256"], "voicing": active_voicing(signal)["active_fraction_voiced"]})
                ctc.append({"parent": identifier, "speaker": row["actor"], "review_stratum": arm,
                            "annotation": text, "playback": {"file": path.name, "sha256": checksum}})
                whisper.append({"id": identifier, "text": text, "file": path.name, "waveform_sha256": checksum,
                                "samples": len(signal), "language": "en", "max_arrival_gap_ms": None})
            print(f"{index + 1}/{len(transfer['rows'])} {case}", flush=True)
    write_json(args.out / "ctc.json", {"review": ctc})
    write_json(args.out / "whisper.json", {"cases": whisper})
    write_json(args.out / "capture.json", {"plan_sha256": args.plan_sha256, "fit_sha256": args.fit_sha256,
                                          "transfer_sha256": args.cohort_sha256, "rows": rows,
                                          "packet_projection": "deterministic" if args.deterministic_packets else "full-matrix"})


def score(args, plan):
    capture = read_pinned(args.capture, args.capture_sha256)
    if capture["plan_sha256"] != args.plan_sha256:
        raise ValueError("This score requires the registered contrast")
    ctc = {row["parent"]: row for row in read_pinned(args.ctc, args.ctc_sha256)["rows"]}
    whisper = {row["id"]: row for row in read_pinned(args.whisper, args.whisper_sha256)["rows"]}
    neutral = {row["case"]: row for row in capture["rows"] if row["arm"] == "neutral"}
    expected = {f"{case}-{arm}" for case in neutral for arm in ARMS}
    if not expected or not ctc.keys() == whisper.keys() == expected == {row["id"] for row in capture["rows"]}:
        raise ValueError("Every registered variant requires both independent clocks")
    for row in capture["rows"]:
        key, text = row["id"], row["text"]
        if not row["sha256"] == ctc[key]["hash"] == whisper[key]["input_sha256"]:
            raise ValueError(f"The clocks used different PCM on {key}")
        count = len(re.findall(r"\w+", text.casefold()))
        delta = row["voicing"] - neutral[row["case"]]["voicing"]
        row.update(reference_words=count, voicing_delta=delta, voicing_error=abs(delta - row["human_delta"]),
                   ctc_edits=round(count * word_error_rate(text, ctc[key]["decoded"])),
                   whisper_edits=round(count * word_error_rate(text, whisper[key]["transcript"])))
    summary = {}
    for arm in ARMS:
        rows = [row for row in capture["rows"] if row["arm"] == arm]
        summary[arm] = {"cases": len(rows), "mean_voicing_error": float(np.mean([row["voicing_error"] for row in rows])),
                        **{key: sum(row[key] for row in rows) for key in ("reference_words", "ctc_edits", "whisper_edits")}}
    stock = summary["neutral"]
    passed = [arm for arm in ARMS[1:] if summary[arm]["mean_voicing_error"] < stock["mean_voicing_error"]
              and all(summary[arm][field] - stock[field] <= plan["max_word_error_increase"] * stock["reference_words"]
                      for field in ("ctc_edits", "whisper_edits"))]
    write_json(args.out, {"scope": "Original CPU HiFT resynthesis from held human neutral mel frames",
                          "capture_sha256": args.capture_sha256, "arms": summary, "passed": passed, "rows": capture["rows"],
                          "packet_projection": capture.get("packet_projection", "full-matrix")})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_command = sub.add_parser("fit")
    render_command = sub.add_parser("render")
    score_command = sub.add_parser("score")
    render_command.add_argument("--deterministic-packets", action="store_true")
    for command in (fit_command, render_command, score_command):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    for command, names in ((fit_command, ("cohort",)), (render_command, ("cohort", "fit")),
                           (score_command, ("capture", "ctc", "whisper"))):
        for name in names:
            command.add_argument(f"--{name}", type=Path, required=True)
            command.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    plan = read_pinned(args.plan, args.plan_sha256)
    {"fit": fit, "render": render, "score": score}[args.command](args, plan)
