"""Evaluate learned residual gains on the frozen default-voice development scripts."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_graded_residual_gain import GAIN_LIMIT, GRADES
from probe_graded_codec_residual import components, original, render
from training_suite.training.sophon_voice.latent_targets import _wav


def replay(args):
    fitted = read_pinned(args.fit / "summary.json", args.fit_sha256)
    conditions = args.fit / "residual-gains.safetensors"
    if digest(conditions) != fitted["checkpoint_sha256"] or fitted["grades"] != list(GRADES):
        raise ValueError("Use the sealed native residual checkpoint and registered grades")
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
    local = load_file(conditions)["gain"]
    if (local.ndim != 3 or local.shape[:2] != (len(fitted["styles"]), len(GRADES))
            or not torch.isfinite(local).all() or ((local - 1.).abs() > GAIN_LIMIT + 1e-6).any()):
        raise ValueError("Invalid bounded per-grade residual gains")
    engine, core = load_audited_engine(args, identity)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("Keep the original native hard-code decoder route")
    gains = local.cuda()
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "cases": len(cases)})
    write_json(args.out / "source.json", dict(identity, scope="Learned residual gain on saved stock Talker frames",
                                             gain_fit_sha256=args.fit_sha256,
                                             original_stock_sha256=seal["capture_sha256"]))
    rows, zeros = [], []
    with torch.inference_mode():
        for case in cases:
            name = case["id"]
            stock = takes[f"{name}-stock"]
            frames, archive = original(capture, stock)
            if stock["tagged_text"] != case["text"] or not stock["native_replay_exact"]:
                raise ValueError("The original stock frames must share the unchanged registered script")
            stock_pieces = components(core.m2, frames, stock["native_adapter_plans"])
            native_width = stock_pieces[0][2].shape[-1]
            if gains.shape[-1] != native_width:
                raise ValueError("The residual fit has a different decoder input channel count")
            style = fitted["styles"].index(case["style"])
            unity = torch.ones_like(gains[style, 0])
            arms = dict(zip(("stock", "zero", *GRADES), (unity, unity, *gains[style]), strict=True))
            for arm, gain in arms.items():
                conditioning = [(codes + residual * gain).transpose(1, 2)
                                for _, codes, residual in stock_pieces]
                pcm = render(engine, core, stock, frames, conditioning)
                if arm in ("stock", "zero") and pcm != archive:
                    raise ValueError(f"Residual replay changed reference {arm} PCM for {name}")
                if render(engine, core, stock, frames, conditioning) != pcm:
                    raise ValueError(f"Residual replay is nondeterministic for {name}-{arm}")
                key = f"{name}-{arm}"
                waveform = args.out / f"{key}.wav"
                _wav(waveform, pcm)
                (args.out / f"{key}.safetensors").hardlink_to(capture / f"{stock['id']}.safetensors")
                checksum = digest(waveform)
                rows.append(dict(stock, id=key, waveform_sha256=checksum, replay_sha256=checksum,
                                 native_replay_exact=True))
                print(f"replay {len(rows)}/{len(expected)} {key} exact", flush=True)
            zeros.append({"id": name, "style": case["style"], "text": case["text"],
                          "zero_pcm_exact": rows[-4]["waveform_sha256"] == rows[-3]["waveform_sha256"],
                          "zero_frames_exact": True})
    target = args.out / "summary.json"
    write_json(target, {"scope": "Exact locked-stock residual gains on the original native decoder",
                        "planned": len(expected), "completed": len(rows), "replay_exact": len(rows), "rows": rows})
    write_json(args.out / "zero-identity.json", {"capture_sha256": digest(target), "rows": zeros})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "stock", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "stock-score-sha256", "stock-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    replay(parser.parse_args())
