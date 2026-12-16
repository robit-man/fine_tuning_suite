"""Evaluate learned residual gains on the frozen default-voice development scripts."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from capture_native_word_mels import load_audited_engine
from fit_graded_native_cadence import retime, timing_weights
from fit_graded_residual_gain import GAIN_LIMIT, GRADES
from fit_graded_source_controls import actuate
from probe_graded_codec_residual import components, original, render
from training_suite.training.sophon_voice.latent_targets import _wav


def replay(args):
    fitted = read_pinned(args.fit / "summary.json", args.fit_sha256)
    cadence = fitted.get("cadence") if args.source_controls else None
    gains = None
    if not args.source_controls:
        conditions = args.fit / "residual-gains.safetensors"
        if digest(conditions) != fitted["checkpoint_sha256"] or fitted["grades"] != list(GRADES):
            raise ValueError("Use the sealed native residual checkpoint and registered grades")
        gains = load_file(conditions)["gain"]
        if (gains.ndim != 3 or gains.shape[:2] != (len(fitted["styles"]), len(GRADES))
                or not torch.isfinite(gains).all() or ((gains - 1.).abs() > GAIN_LIMIT + 1e-6).any()):
            raise ValueError("Invalid bounded per-grade residual gains")
    seal = read_pinned(args.stock / "held-verdict.json", args.stock_score_sha256)
    identity = read_pinned(args.stock / "held/source.json", args.stock_source_sha256)
    plan = read_pinned(args.stock / "registration.json", seal["registration_sha256"])
    supported = (fitted["original_registration_sha256"], fitted["additional_registration_sha256"])
    if (seal["registration_sha256"] not in supported or seal["split"] != "dev"
            or identity["graded_split"] != "dev" or fitted["voice_sha256"] != identity["voice_sha256"]
            or fitted["audit_sha256"] != identity["audit_sha256"]):
        raise ValueError("The held scripts and stock recordings must match the fit's sealed voice and lineage")
    capture = args.stock / "held"
    summary = read_pinned(capture / "summary.json", seal["capture_sha256"])
    cases = [case for case in plan["rows"] if case["split"] == "dev"]
    takes = {row["id"]: row for row in summary["rows"]}
    expected = {f"{case['id']}-{arm}" for case in cases for arm in ("stock", "zero", *GRADES)}
    if takes.keys() != expected or not len(takes) == summary["completed"] == summary["replay_exact"]:
        raise ValueError("Require the complete byte-exact cold-stock source")
    engine, core = load_audited_engine(args, identity)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("Keep the original native hard-code decoder route")
    if gains is not None:
        gains = gains.cuda()
    scope = ("Calibrated pitch and source-noise controls on saved stock Talker frames" if args.source_controls
             else "Learned residual gain on saved stock Talker frames")
    if cadence is not None:
        scope = "Calibrated pitch, harmonic contrast and cadence on saved stock Talker frames"
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "cases": len(cases)})
    write_json(args.out / "source.json", dict(identity, scope=scope, gain_fit_sha256=args.fit_sha256,
                                             original_stock_sha256=seal["capture_sha256"]))
    rows, zeros = [], []
    with torch.inference_mode():
        for case in cases:
            name = case["id"]
            stock = takes[f"{name}-stock"]
            frames, archive = original(capture, stock)
            if stock["tagged_text"] != case["text"] or not stock["native_replay_exact"]:
                raise ValueError("The original stock frames must share the unchanged registered script")
            if args.source_controls:
                batches = []
                mel = replay_observed_mel(engine, core, stock, capture / f"{stock['id']}.wav", vocoder_batches=batches)
                mel = torch.from_numpy(mel).cuda()[None]
                directed = fitted["commands"][case["style"]]
                policy = fitted.get("style_policies", {}).get(case["style"], fitted["policy"])
                zero = np.zeros_like(directed["light"])
                controls = {"stock": zero, "zero": zero, **directed}
                weight, speed = None, {}
                if cadence is not None:
                    weight = timing_weights(mel[0].float().cpu().numpy(), cadence["policy"])
                    speed = cadence["commands"][case["style"]]

                def render_arm(arm):
                    frames, schedule = mel, batches
                    if arm in speed:
                        frames, schedule = retime(mel, batches, weight, speed[arm])
                    return actuate(engine, core.hift, frames, schedule, np.asarray(controls[arm]), policy)

            else:
                stock_pieces = components(core.m2, frames, stock["native_adapter_plans"])
                if gains.shape[-1] != stock_pieces[0][2].shape[-1]:
                    raise ValueError("The residual fit has a different decoder input channel count")
                style = fitted["styles"].index(case["style"])
                unity = torch.ones_like(gains[style, 0])
                arms = dict(zip(("stock", "zero", *GRADES), (unity, unity, *gains[style]), strict=True))

                def render_arm(arm):
                    conditioning = [(codes + residual * arms[arm]).transpose(1, 2)
                                    for _, codes, residual in stock_pieces]
                    return render(engine, core, stock, frames, conditioning), None

            for arm in ("stock", "zero", *GRADES):
                pcm, joins = render_arm(arm)
                if arm in ("stock", "zero") and pcm != archive:
                    raise ValueError(f"Residual replay changed reference {arm} PCM for {name}")
                if render_arm(arm) != (pcm, joins):
                    raise ValueError(f"Residual replay is nondeterministic for {name}-{arm}")
                key = f"{name}-{arm}"
                waveform = args.out / f"{key}.wav"
                _wav(waveform, pcm)
                (args.out / f"{key}.safetensors").hardlink_to(capture / f"{stock['id']}.safetensors")
                checksum = digest(waveform)
                row = dict(stock, id=key, waveform_sha256=checksum, replay_sha256=checksum, native_replay_exact=True)
                if joins is not None:
                    row["vocoder_joins"] = joins
                if cadence is not None:
                    row.update(replay_samples=len(pcm) // 2, audio_seconds=len(pcm) / 48000,
                               cadence_amount=speed.get(arm, 0.))
                rows.append(row)
                print(f"replay {len(rows)}/{len(expected)} {key} exact", flush=True)
            zeros.append({"id": name, "style": case["style"], "text": case["text"],
                          "zero_pcm_exact": rows[-4]["waveform_sha256"] == rows[-3]["waveform_sha256"],
                          "zero_frames_exact": True})
    target = args.out / "summary.json"
    summary_scope = scope if args.source_controls else "Exact locked-stock residual gains on the original native decoder"
    write_json(target, {"scope": summary_scope,
                        "planned": len(expected), "completed": len(rows), "replay_exact": len(rows), "rows": rows})
    write_json(args.out / "zero-identity.json", {"capture_sha256": digest(target), "rows": zeros})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "stock", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "stock-score-sha256", "stock-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--source-controls", action="store_true")
    replay(parser.parse_args())
