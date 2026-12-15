"""Replay the registered pause comparison through the unmodified pitch and excitation paths."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import fit_pause_spectrum
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import read_clip
from fit_opening_acoustics import engine_for
from fit_opening_codes import reserve_device
from fit_pause_context import evidence
from fit_pause_cursor import inputs, rows_for
from fit_pause_spectrum import PauseSpectrum, detector, select
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def checked_mask(clip, row, det):
    if isinstance(det, fit_pause_spectrum.PhaseDetector):
        return det.select(clip, row, verify=True)
    # Verify every prefix was sufficient before any audio is rendered, independently of labels.
    observed = {name: clip[name] for name in ("mel", "features")}
    full = inputs(observed, row, det[0], True)
    for n in np.unique(clip["windows"][:, 1]):
        piece = inputs({k: x[:, :n] for k, x in observed.items()}, row, det[0], True)
        if not np.array_equal(full[:n], piece):
            raise ValueError("Detector consumed unavailable future features")
    return select(observed, row, det)


def preserve_pitch(hift, windows, original, native):
    groups = {}
    for _, off, final in windows:
        groups.setdefault((original.shape[2] - off, bool(final)), []).append(off)

    def restore(module, args, kwargs):
        key = (args[0].shape[2], bool(kwargs.get("finalize", True)))
        batch = torch.cat([original[:, :, i:] for i in groups.pop(key)]).to(args[0])
        if batch.shape != args[0].shape:
            raise ValueError("Incorrect pitch input")
        return (batch,), kwargs

    with hift.f0_predictor.register_forward_pre_hook(restore, with_kwargs=True):
        result = native(hift, windows)
    if groups:
        raise ValueError("Missing original pitch context")
    return result


def render(engine, core, row, frames, clip, mask, model, strength):
    pitch, excitation = sha256(), sha256()
    covered = 0

    def track_pitch(module, args, result):
        pitch.update(result.contiguous().cpu().numpy().tobytes())

    def track_source(module, args, result):
        excitation.update(result[0].contiguous().cpu().numpy().tobytes())

    def verify(features, offset):
        upper = offset + features.shape[-1]
        if not np.array_equal(features[0].float().cpu().numpy(), clip["features"][:, offset:upper]):
            raise ValueError("Different Talker adapter features")
        return features

    def vocode(hift, windows):
        nonlocal covered
        r = windows[0][0]
        original = r.mel_cum
        n = original.shape[2]
        if any(renderer is not r for renderer, _, _ in windows) or not np.array_equal(
            original[0, :, covered:].float().cpu().numpy(), clip["mel"][:, covered:n]
        ):
            raise ValueError("Changed incoming mel")
        covered = n
        if model is None:
            return engine.EN._hift_batch(hift, windows)
        # Feed each scheduled window only decisions for the already available prefix.
        r.mel_cum = model(original, mask[:, :n], strength)
        try:
            return preserve_pitch(hift, windows, original, engine.EN._hift_batch)
        finally:
            r.mel_cum = original

    with ExitStack() as stack:
        stack.enter_context(core.hift.f0_predictor.register_forward_hook(track_pitch))
        stack.enter_context(core.hift.m_source.register_forward_hook(track_source))
        pcm = replay_latents(
            core,
            engine,
            row["language"],
            frames,
            row["native_adapter_plans"],
            row["native_decoder_batches"],
            condition=verify,
            vocode=vocode,
        )
    if covered != mask.shape[1] or pitch.digest() == sha256().digest() or excitation.digest() == sha256().digest():
        raise ValueError("Partial decoder observation")
    return pcm, {"pitch": pitch.hexdigest(), "excitation": excitation.hexdigest()}


@torch.no_grad()
def run(args):
    reserve_device(args.gpu, args.memory_mib)
    p = args.plan.parent
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(p / "fit/fit.json", args.fit_sha256)
    if (
        fit["plan_sha256"] != args.plan_sha256
        or fit["code_sha256"] != digest(Path(fit_pause_spectrum.__file__))
        or plan["arms"] != ["stock", "zero", "low", "wide"]
        or fit["exact_sources"] != 96
    ):
        raise ValueError("Changed pause model or configuration")
    if args.split == "held":
        decision = read_pinned(p / "validation-decision.json", args.validation_sha256)
        if not decision["passes"] or decision["fit_sha256"] != args.fit_sha256 or decision["split"] != "validation":
            raise ValueError("Validation has not qualified the primary model")
    det = detector(p, plan)
    models = {}
    for name, channels in plan["channels"].items():
        model = PauseSpectrum(channels)
        path = p / "fit" / (name + ".safetensors")
        if digest(path) != fit["weights"][name]:
            raise ValueError("Unverified weights")
        model.load_state_dict(load_file(path))
        models[name] = model.eval().cuda()
    rows = rows_for(plan, args.split)
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, read_pinned(args.audit, plan["audit"]))
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    results = []
    for record in evidence(plan, args.split):
        clip, wave = read_clip(Path(plan["capture"]), record)
        key = record["id"]
        row = rows[key]
        path = Path(record["file"]).with_suffix(".safetensors")
        if digest(path) != row["latent_sha256"] or record["waveform_sha256"] != row["waveform_sha256"]:
            raise ValueError("Changed native source")
        frames = load_file(path, device="cuda")["frames"]
        active = checked_mask(clip, row, det)
        mask = torch.from_numpy(active[None]).cuda()
        outputs = {}
        for name in plan["arms"]:
            torch.manual_seed(plan["seed"])
            model = models.get("low" if name == "zero" else name)
            pcm, trace = render(engine, core, row, frames, clip, mask, model, float(name != "zero"))
            if name == "stock":
                base = trace
            dest = args.out / f"{key}-{name}.wav"
            _wav(dest, pcm)
            pin = digest(dest)
            if (
                trace != base
                or len(pcm) != len(wave) * 2
                or ((name in ("stock", "zero") or not active.any()) and pin != row["waveform_sha256"])
            ):
                raise ValueError(f"Clock, pitch or waveform guard failed for {key} {name}")
            outputs[name] = {"file": dest.name, "sha256": pin, **trace}
            print(f"{4 * len(results) + len(outputs)}/{len(rows) * 4} {key} {name}", flush=True)
        results.append(
            {
                "id": key,
                "text": row["tagged_text"],
                "language": row["language"],
                "samples": len(wave),
                "stock_sha256": row["waveform_sha256"],
                "arms": outputs,
                "selected": np.flatnonzero(active).tolist(),
            }
        )
    write_json(
        args.out / "renders.json",
        {
            "rows": results,
            "arms": plan["arms"],
            "split": args.split,
            "code_sha256": digest(Path(__file__)),
            "fit_sha256": args.fit_sha256,
            "plan_sha256": args.plan_sha256,
            "validation_sha256": args.validation_sha256,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("plan", "model", "upstream", "audit", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    cli.add_argument("--validation-sha256")
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--fit-sha256", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--gpu", required=True)
    run(cli.parse_args())
