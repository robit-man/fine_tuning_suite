"""Check energy gradients on equal-clock changes emitted by the original Talker."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_vocoder_energy import differentiable_spread, load_archive, load_model, vocode
from compare_phrase_energy_readouts import paired_ci
from probe_phrase_delivery_gradient import differentiable_mel_summary, load_mel


REFERENCES = ("fixed_excitation", "recomputed_excitation")
GRADIENTS = ("optimizer_mel", "vocoder")


def excitation_response(model, source, mel):
    """Use the audited source layers with the original inference clock and autograd enabled."""
    features = mel.unsqueeze(0)
    model.f0_predictor.to(torch.float64)
    f0 = model.f0_predictor(features.double(), finalize=True).to(features)
    upsampled = model.f0_upsamp(f0[:, None]).transpose(1, 2)
    source._abs = [(None, None, True, 0)]
    try:
        sine, _, _ = source(upsampled)
    finally:
        source._abs = None
        source._cum_out = None
    generator = model.m_source
    excitation = generator.l_tanh(generator.l_linear(sine)).transpose(1, 2)
    return model.decode(features, excitation, finalize=True).squeeze(0)


@torch.no_grad()
def phase_render(model, source, mel, phase=None):
    source._abs = [(None, None, True, 0)] if phase is None else [(0, phase, True, 0)]
    try:
        waveform, excitation = model.inference.__wrapped__(model, mel.unsqueeze(0), finalize=True)
        return waveform.squeeze(0), excitation, source._cum_out[0, 0].clone()
    finally:
        source._abs = None
        source._cum_out = None


def phase_averaged_slope(model, source, mel, original, unshifted):
    """Average the fixed-excitation slope over four initial harmonic phases."""
    baseline, _, initial = phase_render(model, source, mel)
    torch.testing.assert_close(baseline, original, rtol=0, atol=0)
    slopes = [unshifted]
    changed = 0
    for offset in (.25, .5, .75):
        phase = initial.clone()
        phase[1:] += offset / source.upsample_scale
        shifted, excitation, _ = phase_render(model, source, mel, phase)
        if torch.equal(shifted, original):
            slopes.append(unshifted)
            continue
        changed += 1
        waveform = model.decode(mel.unsqueeze(0), excitation, finalize=True).squeeze(0)
        torch.testing.assert_close(waveform.detach(), shifted, rtol=0, atol=0)
        slope, = torch.autograd.grad(differentiable_spread(waveform), mel)
        slopes.append(slope)
    return torch.stack(slopes).mean(0), changed


def stock_gradients(model, source, base, weights, *, differentiate_excitation=False, phase_average=False):
    with torch.no_grad():
        audio, excitation = vocode(model, source, base)
        fixed_audio = model.decode(base.unsqueeze(0), excitation, finalize=True).squeeze(0)
        torch.testing.assert_close(fixed_audio, audio, rtol=0, atol=0)
        anchor = differentiable_spread(audio)
    mel = base.clone().requires_grad_()
    candidate_audio = model.decode(mel.unsqueeze(0), excitation, finalize=True).squeeze(0)
    vocoder, = torch.autograd.grad(differentiable_spread(candidate_audio), mel)
    incumbent, = torch.autograd.grad(differentiable_mel_summary(mel.double()) @ weights, mel)
    gradients = {"optimizer_mel": incumbent, "vocoder": vocoder}
    if differentiate_excitation:
        full = excitation_response(model, source, mel)
        torch.testing.assert_close(full.detach(), audio, rtol=0, atol=0)
        gradients["vocoder_with_excitation"], = torch.autograd.grad(differentiable_spread(full), mel)
    phase_changes = None
    if phase_average:
        gradients["phase_averaged_vocoder"], phase_changes = phase_averaged_slope(model, source, mel, audio, vocoder)
        with torch.no_grad():
            restored, _ = vocode(model, source, base)
            torch.testing.assert_close(restored, audio, rtol=0, atol=0)
    if any(not torch.isfinite(gradient).all() or gradient.norm() <= 0 for gradient in gradients.values()):
        raise ValueError("Expected finite, nonzero energy gradients from all registered objectives")
    return anchor, excitation, gradients, phase_changes


def perturb(model, source, base, delta, anchor, excitation, gradients, scales):
    slopes = {name: float((gradient.double() * delta.double()).sum()) for name, gradient in gradients.items()}
    comparisons = []
    with torch.no_grad():
        for scale in scales:
            changed = base + scale * delta
            fixed = model.decode(changed.unsqueeze(0), excitation, finalize=True).squeeze(0)
            whole, _ = vocode(model, source, changed)
            comparisons.append({"scale": scale, "fixed_excitation": float(differentiable_spread(fixed) - anchor),
                                "recomputed_excitation": float(differentiable_spread(whole) - anchor),
                                **{name: slope * scale for name, slope in slopes.items()}})
    return {"mel_change_rms": float(delta.square().mean().sqrt()), "slopes_db": slopes, "comparisons": comparisons}


def metrics(rows, scales, methods=GRADIENTS):
    scripts = np.array([row["script"] for row in rows])
    output = []
    for index, scale in enumerate(scales):
        values = {name: np.array([row["comparisons"][index][name] for row in rows])
                  for name in (*REFERENCES, *methods)}
        result = {"scale": scale, "references": {}}
        for name in REFERENCES:
            truth = values[name]
            errors = {method: np.abs(values[method] - truth) for method in methods}
            result["references"][name] = {
                "absolute_response_median_db": float(np.median(np.abs(truth))),
                "mae_db": {method: float(error.mean()) for method, error in errors.items()},
                "sign_matches": {method: int(np.sum(np.sign(values[method]) == np.sign(truth))) for method in methods},
                "vocoder_minus_mel_error_ci95_db": paired_ci(errors["vocoder"], errors["optimizer_mel"], scripts),
            }
            if "vocoder_with_excitation" in methods:
                result["references"][name]["excitation_minus_fixed_error_ci95_db"] = paired_ci(
                    errors["vocoder_with_excitation"], errors["vocoder"], scripts)
            if "phase_averaged_vocoder" in methods:
                result["references"][name]["phase_average_minus_fixed_error_ci95_db"] = paired_ci(
                    errors["phase_averaged_vocoder"], errors["vocoder"], scripts)
        output.append(result)
    return output


def eligible_directions(rows, sources):
    eligible, excluded = [], []
    for row in rows:
        takes = row["arms"]
        stock_clock = sources[takes["stock"]["waveform"]][1]["mel_shape"]
        for name, take in takes.items():
            if name == "stock":
                continue
            clock = sources[take["waveform"]][1]["mel_shape"]
            if clock == stock_clock:
                eligible.append((row["id"], name))
            else:
                excluded.append({"id": row["id"], "arm": name, "style": row["style"],
                                 "stock_frames": stock_clock[1], "directed_frames": clock[1]})
    return eligible, excluded


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Direction comparison is scoped to CPU")
    torch.set_num_threads(args.threads)
    plan = read_pinned(args.plan, args.plan_sha256)
    archive = plan["archive"]
    capture = read_pinned(Path(archive["path"]), archive["sha256"])
    rows, sources, audit, previous = load_archive(capture, args.out)
    weights = Path(plan["optimizer_weights"]["path"])
    if digest(weights) != plan["optimizer_weights"]["sha256"]:
        raise ValueError("Expected the exact mel energy coefficients from the optimizer")
    with np.load(weights, allow_pickle=False) as source:
        mel_weights = torch.from_numpy(source["optimizer_mel_terms"].copy()).double()
    scales = plan["scales"]
    if not scales or sorted(set(scales)) != scales or not 0 < scales[0] <= scales[-1] < 1:
        raise ValueError("Direction comparisons need distinct increasing local step fractions")
    eligible, excluded = eligible_directions(rows, sources)
    if [list(value) for value in sorted(eligible)] != plan["eligible"] or len(eligible) + len(excluded) != 288:
        raise ValueError("The original comparison clocks differ from the exact-length registration")
    model, source = load_model(Path(capture["upstream"]), audit, Path(capture["weights"]), capture["phase_seed"])
    contrasts = {(row["id"], row["arm"]): row for row in previous["rows"]}
    matched = set(eligible)
    results, phase_support = [], {}
    for row in rows:
        names = [name for name in row["arms"] if (row["id"], name) in matched]
        if not names:
            continue
        base = torch.from_numpy(load_mel(sources[row["arms"]["stock"]["waveform"]]).copy())
        anchor, excitation, gradients, phase_changes = stock_gradients(
            model, source, base, mel_weights, differentiate_excitation=args.differentiate_excitation,
            phase_average=args.phase_average)
        if phase_changes is not None:
            phase_support[row["id"]] = phase_changes
        for name in names:
            target = torch.from_numpy(load_mel(sources[row["arms"][name]["waveform"]]).copy())
            record = perturb(model, source, base, target - base, anchor, excitation, gradients, scales)
            comparison = contrasts[row["id"], name]
            results.append({"id": row["id"], "style": row["style"], "script": row["script"], "arm": name,
                            "native_full_change_db": comparison["observed_db"], **record})
            print(f"{len(results)}/{len(eligible)} {row['id']} {name} energy direction measured", flush=True)
    methods = GRADIENTS
    if args.differentiate_excitation:
        methods += ("vocoder_with_excitation",)
    if args.phase_average:
        if not any(phase_support.values()):
            raise ValueError("None of the diagnostic shifts changed the waveform")
        methods += ("phase_averaged_vocoder",)
    write_json(args.out, {"scope": plan["scope"], "plan_sha256": args.plan_sha256, "script_sha256": digest(Path(__file__)),
                          "gradient_methods": methods, "phase_shifts_changing_audio_by_anchor": phase_support,
                          "archived_contrasts": 288, "eligible": len(results), "excluded": excluded,
                          "scripts": len({row["script"] for row in results}), "metrics": metrics(results, scales, methods),
                          "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--differentiate-excitation", action="store_true")
    parser.add_argument("--phase-average", action="store_true")
    run(parser.parse_args())
