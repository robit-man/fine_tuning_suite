"""Measure the original HiFT waveform as a possible relative energy training signal."""

from argparse import ArgumentParser, Namespace
from functools import lru_cache
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import librosa
import numpy as np
from safetensors.torch import load_file
import soundfile
import torch
from torch.nn.functional import conv1d, pad

from audit_opening_breath import digest, read_pinned, write_json
from compare_phrase_energy_readouts import paired_ci
from confirm_phrase_energy_readout import load_inputs
from fit_talker_strength_readout import decoder_mels, register_rows
from probe_perceived_strength import (ACOUSTIC_HOP, ACOUSTIC_RATE, ACOUSTIC_WINDOW,
                                      relative_rms_spread, rms_frames)
from probe_phrase_delivery_gradient import load_mel
from training_suite.training.sophon_voice.audit import _verified_sources


SAMPLE_RATE = 24000
HOP = 480
PREFLIGHT_ARMS = {"stock", "shared-full-150", "lexical-150"}
BASELINES = ("optimizer_mel_terms", "refit_mel_only", "active_mel")


def waveform_spread(signal):
    _, rms, percentile, active = rms_frames(signal, SAMPLE_RATE)
    return float(relative_rms_spread(rms, percentile, active))


@lru_cache(maxsize=1)
def resampler_filters():
    """Measure the offline 24 to 16 kHz converter's three input phases."""
    origin = 12288
    output_origin = 2 * origin // 3
    responses = []
    for phase in range(3):
        pulse = np.zeros(2 * origin)
        pulse[origin + phase] = 1.
        responses.append(librosa.resample(pulse, orig_sr=SAMPLE_RATE, target_sr=ACOUSTIC_RATE))
    responses = np.asarray(responses)
    support = np.flatnonzero(np.any(np.abs(responses) > 1e-10, axis=0))
    radius = 3 * int(np.abs(support - output_origin).max()) + 2
    # A shift of three input samples shifts the output by two samples.
    positions, phases = np.divmod(np.arange(-radius, radius + 1), 3)
    even = output_origin - 2 * positions
    filters = np.stack((responses[phases, even], responses[phases, even + 1]))
    return torch.from_numpy(filters[:, None, :]), radius


def resample_energy(signal):
    filters, radius = resampler_filters()
    padded = pad(signal.double()[None, None], (radius, radius))
    interleaved = conv1d(padded, filters, stride=3)[0].T.flatten()
    rounded = (2 * len(signal) + 1) // 3
    ceiling = (2 * len(signal) + 2) // 3
    return pad(interleaved[:rounded], (0, ceiling - rounded))


def differentiable_spread(signal):
    """Compute the archived relative level statistic with gradients to the waveform."""
    at_rate = resample_energy(signal)
    boundary = ACOUSTIC_WINDOW // 2
    windows = pad(at_rate, (boundary, boundary)).unfold(0, ACOUSTIC_WINDOW, ACOUSTIC_HOP)
    rms = windows.square().mean(-1).clamp_min(1e-18).sqrt()
    active = rms >= torch.quantile(rms, .9) * .1
    quantiles = rms.new_tensor([.1, .9])
    return torch.quantile(20 * rms[active].log10(), quantiles).diff().squeeze(0)


def load_model(upstream, audit, weights, seed):
    if _verified_sources(upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Vocoder comparison requires the unmodified audited Sophon source")
    if digest(weights) != audit["assets"]["e2/hift.safetensors"]["sha256"]:
        raise ValueError("Vocoder comparison requires the original HiFT weights")
    sys.path.insert(0, str(upstream))
    from sophon_expressive.e2_model import build_hift
    from sophon_expressive.hift_abs import patch

    torch.manual_seed(seed)
    model = build_hift().eval().requires_grad_(False)
    model.load_state_dict(load_file(weights, device="cpu"), strict=True)
    return model, patch(model)


def vocode(model, source, mel):
    source._abs = [(None, None, True, 0)]
    try:
        # Call the original inference body so autograd records it when enabled.
        wave, excitation = model.inference.__wrapped__(model, mel.unsqueeze(0), finalize=True)
    finally:
        source._abs = None
        source._cum_out = None
    if wave.shape != (1, mel.shape[-1] * HOP) or not torch.isfinite(wave).all():
        raise ValueError("Whole-utterance HiFT did not reproduce the native sample clock")
    return wave.squeeze(0), excitation


def check_gradient(render, mel):
    value = mel.clone().requires_grad_(True)
    waveform = render(value)
    level = differentiable_spread(waveform)
    gradient, = torch.autograd.grad(level, value)
    norm = gradient.norm()
    if not torch.isfinite(gradient).all() or norm <= 0:
        raise ValueError("No finite relative-energy gradient reached the decoder mel")
    direction = gradient / norm
    checks = []
    with torch.no_grad():
        for step in (2e-4, 1e-4):
            high = differentiable_spread(render(mel + step * direction))
            low = differentiable_spread(render(mel - step * direction))
            estimate = float((high - low) / (2 * step))
            checks.append({"mel_step": step, "finite_difference": estimate,
                           "relative_error": abs(estimate / float(norm) - 1)})
    rate_difference = abs(float(level.detach()) - waveform_spread(waveform.detach().numpy()))
    return {"gradient_norm": float(norm), "checks": checks, "resampler_difference_db": rate_difference,
            "passed": min(row["relative_error"] for row in checks) <= .1 and rate_difference <= .1}


def fixed_excitation_gradient(model, source, mel):
    with torch.no_grad():
        original, excitation = vocode(model, source, mel)

    def render(value):
        return model.decode(x=value.unsqueeze(0), s=excitation, finalize=True).squeeze(0)

    with torch.no_grad():
        torch.testing.assert_close(render(mel), original, atol=0, rtol=0)
    gradient = check_gradient(render, mel)
    return {**gradient, "baseline_waveform_exact": True,
            "scope": "Partial derivative through original HiFT decoder with its stock excitation held fixed"}


def measure(model, source, mel, path, pin, samples):
    original, rate = soundfile.read(path, dtype="float32")
    if digest(path) != pin or rate != SAMPLE_RATE or original.shape != (samples,):
        raise ValueError("Original waveform digest or native sample clock changed")
    started = perf_counter()
    with torch.no_grad():
        wave, _ = vocode(model, source, mel)
    if wave.shape != original.shape:
        raise ValueError("Vocoder and original output lengths differ")
    return {"original_db": waveform_spread(original), "whole_vocoder_db": waveform_spread(wave.numpy()),
            "render_seconds": perf_counter() - started}


def compare(samples, previous):
    by_case = {(row["id"], row["arm"]): row for row in samples}
    identities = {row["id"] for row in previous["rows"]}
    paired = {(row["id"], row["arm"]) for row in previous["rows"]}
    expected = paired | {(case, "stock") for case in identities}
    if len(paired) != len(previous["rows"]) or by_case.keys() != expected or len(by_case) != len(samples):
        raise ValueError("The original stock and directed waveform counts must match the registered contrasts")
    rows = []
    for observed in previous["rows"]:
        identifier, arm = observed["id"], observed["arm"]
        delta = by_case[identifier, arm]["whole_vocoder_db"] - by_case[identifier, "stock"]["whole_vocoder_db"]
        measured = by_case[identifier, arm]["original_db"] - by_case[identifier, "stock"]["original_db"]
        np.testing.assert_allclose(measured, observed["observed_db"], atol=2e-5)
        rows.append({**observed, "predictions_db": {**observed["predictions_db"], "whole_vocoder": delta}})
    scripts = np.array([row["script"] for row in rows])
    errors = {name: np.array([abs(row["predictions_db"][name] - row["observed_db"]) for row in rows])
              for name in (*BASELINES, "whole_vocoder")}
    intervals = {name: paired_ci(errors["whole_vocoder"], errors[name], scripts) for name in BASELINES}
    return {"contrasts": len(rows), "scripts": len(set(scripts)), "rows": rows,
            "mae_db": {name: float(values.mean()) for name, values in errors.items()},
            "whole_vocoder_difference_ci95_db": intervals,
            "admit_fresh_capture_check": all(ci[-1] < 0 for ci in intervals.values())}


def confirm(cli, plan):
    archived = plan["archive"]
    archive_plan = read_pinned(Path(archived["plan"]), archived["plan_sha256"])
    archive_result = read_pinned(Path(archived["result"]), archived["result_sha256"])
    if (archive_result["plan_sha256"] != archived["plan_sha256"] or archive_result["waveforms"] != 312
            or not archive_result["admit_fresh_capture_check"]):
        raise ValueError("Fresh vocoder scoring requires the completed qualifying archive comparison")
    registration = plan["registration"]
    fresh = load_inputs(Namespace(registration=Path(registration["path"]), registration_sha256=registration["sha256"]))
    mels = Path(plan["mels"])
    observations = read_pinned(mels, cli.fresh_mels_sha256)
    baseline = read_pinned(Path(plan["comparison"]), cli.fresh_comparison_sha256)
    if (baseline["mel_receipt_sha256"] != cli.fresh_mels_sha256 or baseline["waveforms"] != 72 or baseline["pairs"] != 48
            or observations["registration_sha256"] != registration["sha256"]
            or baseline["registration_sha256"] != registration["sha256"] or len(observations["rows"]) != 72):
        raise ValueError("Fresh scoring requires the complete pinned original PCM replay and mel baseline comparison")
    audit_item = fresh["native_audit"]
    audit = read_pinned(Path(audit_item["path"]), audit_item["sha256"])
    model, source = load_model(Path(archive_plan["upstream"]), audit, Path(archive_plan["weights"]),
                               archive_plan["phase_seed"])
    samples = []
    for count, item in enumerate(observations["rows"], 1):
        path = mels.parent / item["mel"]
        if path.name != item["mel"] or digest(path) != item["mel_sha256"]:
            raise ValueError("The fresh decoder mel digest changed")
        mel = torch.from_numpy(np.load(path, allow_pickle=False))
        estimate = measure(model, source, mel, Path(item["waveform"]), item["waveform_sha256"], mel.shape[1] * HOP)
        samples.append({"id": item["case"], "style": item["style"], "arm": item["arm"], **estimate,
                        "waveform_sha256": item["waveform_sha256"], "mel_sha256": item["mel_sha256"]})
        print(f"{count}/72 {item['case']} {item['arm']} relative RMS spread measured", flush=True)
    previous = {"rows": [{**row, "id": row["case"]} for row in baseline["rows"]]}
    result = compare(samples, previous)
    result["confirm_forward_accuracy"] = result.pop("admit_fresh_capture_check")
    write_json(cli.out, {"scope": plan["scope"], "plan_sha256": cli.plan_sha256, "waveforms": len(samples),
                         "script_sha256": digest(Path(__file__)), "archive_result_sha256": archived["result_sha256"],
                         "phase_seed": archive_plan["phase_seed"], "mel_receipt_sha256": cli.fresh_mels_sha256,
                         "fresh_baseline_sha256": cli.fresh_comparison_sha256, "samples": samples, **result})


def load_archive(plan, output):
    args = Namespace(out=output, **plan["capture_inputs"])
    for name in ("calibration", "direction", "native_mels", "stock", "capture"):
        setattr(args, name, Path(getattr(args, name)))
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    audit_item = calibration["sources"]["native_audit"]
    audit = read_pinned(Path(audit_item["path"]), audit_item["sha256"])
    previous_item = plan["archived_comparison"]
    previous = read_pinned(Path(previous_item["path"]), previous_item["sha256"])
    if previous["native_mels_sha256"] != args.native_mels_sha256 or previous["comparisons"] != 288:
        raise ValueError("The archived mel and held-script readout receipts disagree")
    rows, settings, capture_receipts = register_rows(args, calibration, direction)
    sources = decoder_mels(args, rows, settings, capture_receipts)
    return rows, sources, audit, previous


def run(cli):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("This comparison is scoped to CPU")
    torch.set_num_threads(cli.threads)
    plan = read_pinned(cli.plan, cli.plan_sha256)
    if cli.fresh_mels_sha256:
        return confirm(cli, plan)
    rows, sources, audit, previous = load_archive(plan, cli.out)
    model, source = load_model(Path(plan["upstream"]), audit, Path(plan["weights"]), plan["phase_seed"])
    takes = [(row["id"], arm, take) for row in rows for arm, take in row["arms"].items()]
    expected = 312
    if cli.preflight:
        takes = [item for item in takes if item[0] == plan["preflight_case"] and item[1] in PREFLIGHT_ARMS]
        expected = 3
    elif cli.gradient_panel:
        takes = [item for item in takes if item[1] == "stock"]
        expected = 24
    samples, gradients = [], {}
    if len(takes) != expected:
        raise ValueError("Incomplete registered archive for this experiment")
    for count, (identifier, arm, take) in enumerate(takes, 1):
        path = take["waveform"]
        mel = torch.from_numpy(load_mel(sources[path]).copy())
        estimate = measure(model, source, mel, path, take["waveform_sha256"], take["replay_samples"])
        samples.append({"id": identifier, "arm": arm, **estimate,
                        "waveform_sha256": take["waveform_sha256"], "mel_sha256": sources[path][1]["mel_sha256"]})
        if cli.gradient_panel or (cli.preflight and arm == "stock"):
            gradients[identifier] = (fixed_excitation_gradient(model, source, mel) if cli.gradient_panel or cli.fixed_excitation
                                     else check_gradient(lambda value: vocode(model, source, value)[0], mel))
        print(f"{count}/{len(takes)} {identifier} {arm} relative RMS spread measured", flush=True)
    result = {"scope": "Whole-utterance original HiFT on CPU compared with archived original streaming PCM",
              "torch": torch.__version__, "librosa": librosa.__version__,
              "plan_sha256": cli.plan_sha256, "script_sha256": digest(Path(__file__)),
              "phase_seed": plan["phase_seed"], "waveforms": len(samples), "samples": samples}
    if cli.preflight:
        result["gradient"] = gradients[plan["preflight_case"]]
    elif cli.gradient_panel:
        result.update(gradients=gradients, passed_cases=sum(item["passed"] for item in gradients.values()))
    else:
        result.update(compare(samples, previous))
    write_json(cli.out, result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--gradient-panel", action="store_true",
                      help="Check all 24 archived stock mels with fixed excitation")
    cli.add_argument("--fixed-excitation", action="store_true",
                     help="In the preflight, verify the partial derivative with stock excitation frozen")
    cli.add_argument("--fresh-mels-sha256")
    cli.add_argument("--fresh-comparison-sha256")
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    if args.fixed_excitation and not args.preflight:
        cli.error("the fixed-excitation flag requires the preflight")
    if bool(args.fresh_mels_sha256) != bool(args.fresh_comparison_sha256):
        cli.error("fresh scoring requires the exact PCM replay and frozen baseline comparison")
    if args.fresh_mels_sha256 and (args.preflight or args.gradient_panel):
        cli.error("fresh scoring uses the fixed archive candidate")
    run(args)
