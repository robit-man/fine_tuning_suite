"""Check a differentiable E2 velocity calculation against original cached replay."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from hift_reference_oracle import verify
from native_delivery_pitch import load_engine
from probe_native_pitch_trajectory import register_cases
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import replay_latents


PROBE_STEPS = (.02, .01, .005, .0025, .00125)
DERIVATIVE_RELATIVE_LIMIT = .02
DERIVATIVE_ABSOLUTE_LIMIT = 5e-5


def compare_velocity(estimator, buffers):
    graph = buffers["graph"]
    original = buffers["mr"]
    width = buffers["L"]

    def velocity(features):
        # Use the original padded layout, rotary positions, attention mask and cached keys and values.
        return estimator(buffers["xr"], features, buffers["cr"], buffers["sp"], buffers["t"], width,
                         buffers["KV"], buffers["frc"], buffers["frn"], buffers["kb"])[0]

    graph.replay()
    native = buffers["out"][0].clone()
    with torch.enable_grad():
        local = original[:1, :, -width:].detach().clone().requires_grad_(True)
        row = torch.cat((original[:1, :, :-width], local), dim=-1)
        features = torch.cat((row, original[1:]), dim=0)
        eager = velocity(features)
        probe = torch.linspace(-1, 1, eager[0].numel(), device=eager.device).reshape_as(eager[:1])
        scalar = (eager[:1] * probe).mean()
        gradient, = torch.autograd.grad(scalar, local)
    if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
        raise ValueError("the original E2 estimator did not provide a finite active-row gradient")
    direction = gradient / gradient.square().mean().sqrt()
    expected = float((gradient * direction).sum())
    measurements = []
    try:
        for step in PROBE_STEPS:
            projected, direct_scores, forward_errors = [], [], []
            for sign in (1, -1):
                original[:1, :, -width:].copy_(local.detach() + sign * step * direction)
                graph.replay()
                changed = buffers["out"][0][:1]
                direct = velocity(original)[:1]
                projected.append(float((changed * probe).mean()))
                direct_scores.append(float((direct * probe).mean()))
                forward_errors.append(float((direct - changed).abs().max()))
            actual = (projected[0] - projected[1]) / (2 * step)
            direct_derivative = (direct_scores[0] - direct_scores[1]) / (2 * step)
            residual = abs(actual - expected)
            measurements.append({"step": step, "native_derivative": actual, "absolute_error": residual,
                                 "relative_error": residual / abs(expected), "uncaptured_derivative": direct_derivative,
                                 "perturbed_max_velocity_error": max(forward_errors),
                                 "matches": residual <= max(DERIVATIVE_ABSOLUTE_LIMIT,
                                                           DERIVATIVE_RELATIVE_LIMIT * abs(expected))})
    finally:
        original[:1, :, -width:].copy_(local.detach())
        graph.replay()
    eager_close = torch.allclose(native, eager.detach(), rtol=2e-5, atol=5e-6)
    restored = torch.equal(native, buffers["out"][0])
    return {"expected_derivative": expected, "differences": measurements,
            "eager_native_max_mel_error": float((native - eager).abs().max().detach()),
            "eager_native_matched": eager_close, "original_velocity_restored": restored,
            "derivative_matches": all(item["matches"] for item in measurements[-2:]),
            "mel_frames": width}


@torch.no_grad()
def audit_case(engine, core, frames, capture, archived):
    native_graph = engine.EN._kvc_graph
    observations = []

    def observe_graph(*args):
        buffers = native_graph(*args)
        if observations:
            return buffers

        def replay():
            if observations:
                buffers["graph"].replay()
            else:
                observations.append(compare_velocity(lambda *inputs: engine.EN._est_new_g(args[1].est, *inputs), buffers))

        return {**buffers, "graph": SimpleNamespace(replay=replay)}

    engine.EN._kvc_graph = observe_graph
    try:
        emitted = replay_latents(core, engine, capture["language"], frames, capture["native_adapter_plans"],
                                 capture["native_decoder_batches"])
    finally:
        engine.EN._kvc_graph = native_graph
    return {"native_pcm_matched": emitted == archived, "cached_velocity": observations[0] if observations else None}


@torch.no_grad()
def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("the cached E2 gradient probe requires its exact broker CUDA scope")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the cached acoustic path differs from the verified native release")
    verify_speech_assets(args.model, audit)
    plan, captures, _, cases = register_cases(args)
    selected, style_counts, seen_waveforms = [], Counter(), set()
    for key in cases:
        entry = plan["examples"][key]
        style = entry["style"]
        waveform = plan["trajectories"][entry["trajectory"]]["waveform_sha256"]
        if style_counts[style] < 2 and waveform not in seen_waveforms:
            selected.append((style, key))
            style_counts[style] += 1
            seen_waveforms.add(waveform)
    if len(style_counts) != 5 or set(style_counts.values()) != {2}:
        raise ValueError("expected two distinct native waveforms for each voiced optimizer style")
    torch.manual_seed(20261211)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.with_suffix(".ready").touch(exist_ok=False)
    rows = []
    for index, (style, key) in enumerate(selected, 1):
        name = plan["examples"][key]["trajectory"]
        registered = plan["trajectories"][name]
        path = Path(registered["path"])
        source = path.with_suffix(".wav")
        verify(path, registered["latent_sha256"])
        verify(source, registered["waveform_sha256"])
        with wave.open(str(source), "rb") as wav:
            archived = wav.readframes(wav.getnframes())
        frames = load_file(path, device="cuda")["frames"]
        observed = audit_case(engine, core, frames, captures[name], archived)
        rows.append({"case": key, "style": style, "waveform_sha256": registered["waveform_sha256"], **observed})
        print(f"progress {index}/{len(selected)} {key} pcm={observed['native_pcm_matched']}", flush=True)
    passed = sum(row["native_pcm_matched"] and row["cached_velocity"] is not None
                 and all(row["cached_velocity"][key] for key in ("eager_native_matched", "original_velocity_restored", "derivative_matches"))
                 for row in rows)
    write_json(args.out, {"scope": "First cached E2 velocity substep on two distinct recordings per voiced training style.",
                          "source_sha256": digest(Path(__file__)), "audit_sha256": args.audit_sha256,
                          "panel_sha256": args.panel_sha256, "pitch_sha256": args.pitch_sha256,
                          "trajectories_sha256": args.trajectories_sha256, "steps": PROBE_STEPS,
                          "required_steps": PROBE_STEPS[-2:], "derivative_relative_limit": DERIVATIVE_RELATIVE_LIMIT,
                          "derivative_absolute_limit": DERIVATIVE_ABSOLUTE_LIMIT,
                          "registered": len(rows), "passed": passed, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "panel", "pitch", "trajectories", "targets", "stock", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "panel", "pitch", "trajectories"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
