"""Generate held graded speech with native timing and pinned acoustic controls."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_graded_native_advance import GRADES
from fit_signed_native_advance import approved_model
from training_suite.training.sophon_voice.advance import controls_digest
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest, _wav


ARMS = ("stock", "zero", *GRADES)


def capture(args):
    audit, spec = approved_model(args)
    fit = read_pinned(args.fit / "summary.json", args.fit_sha256)
    stock = read_pinned(args.stock / "held/source.json", args.stock_source_sha256)
    terminal = read_pinned(args.terminal, stock["punctuation_fit_sha256"])
    plan = read_pinned(args.stock / "registration.json", args.registration_sha256)
    if (args.registration_sha256 not in (fit["original_registration_sha256"], fit["additional_registration_sha256"])
            or spec.LA != fit["lookahead"] or fit["audit_sha256"] != args.audit_sha256
            or fit["voice_sha256"] != audit["conditioning"]["sha256"] or fit["voice_sha256"] != stock["voice_sha256"]
            or not terminal["qualifies_for_native_replay"]):
        raise ValueError("Use the sealed held registration, original voice and approved terminal control")
    checkpoint = args.fit / "advance.safetensors"
    if digest(checkpoint) != fit["weights_sha256"]:
        raise ValueError("Changed fitted native advance weights")
    weights = load_file(checkpoint)
    blocked = set(fit["fitting_text_sha256"])
    panel, seeds, controls = [], {}, {}
    for index, case in enumerate(plan["rows"]):
        if case["split"] != "dev":
            continue
        if transcript_digest(case["text"]) in blocked:
            raise ValueError("A held prompt occurs in the native advance fit")
        light, strong = weights[case["style"]]
        zero = torch.zeros_like(light)
        if args.changed_strong_only:
            if torch.count_nonzero(light):
                raise ValueError("A strong-only comparison requires unchanged light controls")
            if not torch.count_nonzero(strong):
                continue
            pairs = (("stock", zero), ("strong", strong))
        else:
            pairs = zip(ARMS, (zero, zero, light, strong), strict=True)
        for arm, condition in pairs:
            key = f"{case['id']}-{arm}"
            panel.append((key, "en", case["text"]))
            seeds[key] = stock["seed"] + index
            controls[key] = condition
    if not panel:
        raise ValueError("The pinned registration has no requested advance comparison")
    delivery = {key: None for key in controls}
    identity = dict(stock, graded_split="dev", script_registration_sha256=args.registration_sha256,
                    grading_fit_sha256=args.fit_sha256, advance_controls_sha256=controls_digest(controls),
                    delivery_panel_sha256=delivery_panel_digest(delivery, seeds),
                    changed_strong_only=args.changed_strong_only)
    result = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel, seed=stock["seed"],
        lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity, max_audio_hours=.35,
        track_cursors=True, track_advance=True, track_text_memory=True, independent_render_phase=True,
        advance_controls=controls, advance_lookahead=spec.LA, restore_advance_phase=True,
        advance_mode=fit.get("advance_mode", "tilt"),
        delivery_conditions=delivery, case_seeds=seeds, punctuation_fit=terminal)
    if result["planned"] != len(panel) or result["completed"] != result["replay_exact"] or result["completed"] != len(panel):
        raise ValueError("The original Talker must reproduce every newly generated take")


def apply(args):
    from capture_native_word_mels import load_audited_engine
    from capture_strength_mels import replay_observed_mel
    from fit_graded_source_controls import actuate

    stock_score = read_pinned(args.stock / "held-verdict.json", args.stock_score_sha256)
    reference = read_pinned(args.stock / "held/summary.json", stock_score["capture_sha256"])
    original = {row["id"]: row for row in reference["rows"]}
    source = read_pinned(args.capture / "source.json", args.source_sha256)
    raw = read_pinned(args.capture / "summary.json", args.capture_sha256)
    spectral = read_pinned(args.spectral / "summary.json", args.spectral_sha256)
    if (source["script_registration_sha256"] != stock_score["registration_sha256"]
            or source["audit_sha256"] != args.audit_sha256 or source["voice_sha256"] != spectral["voice_sha256"]
            or args.capture_sha256 == stock_score["capture_sha256"]
            or raw["completed"] != raw["planned"] or raw["completed"] != raw["replay_exact"]):
        raise ValueError("Use a complete fresh native capture with the matching original acoustic control")
    plan = read_pinned(args.stock / "registration.json", stock_score["registration_sha256"])
    cases = {row["id"]: row for row in plan["rows"] if row["split"] == "dev"}
    if {row["id"] for row in raw["rows"]} != {f"{case}-{arm}" for case in cases for arm in ARMS}:
        raise ValueError("Fresh native timing must cover every registered held arm")
    engine, core = load_audited_engine(args, source)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "cases": len(cases)})
    write_json(args.out / "source.json", dict(source, scope="Original native advance with frozen acoustic commands",
                                             native_capture_sha256=args.capture_sha256, acoustic_fit_sha256=args.spectral_sha256))
    rows, zeros = [], []
    for taken in raw["rows"]:
        key = taken["id"]
        identifier, arm = key.rsplit("-", 1)
        case = cases[identifier]
        waveform = args.capture / f"{key}.wav"
        latent = waveform.with_suffix(".safetensors")
        if (taken["tagged_text"] != case["text"] or not taken["native_replay_exact"]
                or digest(waveform) != taken["waveform_sha256"] or digest(latent) != taken["latent_sha256"]):
            raise ValueError(f"Fresh native playback evidence changed for {key}")
        batches = []
        mel = replay_observed_mel(engine, core, taken, waveform, vocoder_batches=batches)
        mel = torch.from_numpy(mel).cuda()[None]
        directed = spectral["commands"][case["style"]]
        policy = spectral.get("style_policies", {}).get(case["style"], spectral["policy"])
        amount = np.asarray(directed[arm]) if arm in GRADES else np.zeros_like(directed["light"])
        pcm, joins = actuate(engine, core.hift, mel, batches, amount, policy)
        if len(pcm) != 2 * taken["replay_samples"]:
            raise ValueError(f"Frozen acoustic controls must preserve fresh native timing for {key}")
        if arm in ("stock", "zero"):
            if taken["waveform_sha256"] != original[f"{identifier}-stock"]["waveform_sha256"]:
                raise ValueError(f"The native advance capture diverged from the exact stock reference for {key}")
            (args.out / waveform.name).hardlink_to(waveform)
            checksum = taken["waveform_sha256"]
        else:
            if actuate(engine, core.hift, mel, batches, amount, policy) != (pcm, joins):
                raise ValueError(f"Frozen acoustic controls must repeat exactly for {key}")
            target = args.out / waveform.name
            _wav(target, pcm)
            checksum = digest(target)
        (args.out / latent.name).hardlink_to(latent)
        rows.append(dict(taken, waveform_sha256=checksum, replay_sha256=checksum, vocoder_joins=joins))
        print(f"replay {len(rows)}/{len(raw['rows'])} {key} exact", flush=True)
    keyed = {row["id"]: row for row in rows}
    for identifier, case in cases.items():
        stock, zero = (keyed[f"{identifier}-{arm}"] for arm in ("stock", "zero"))
        controls = [load_file(args.out / f"{item['id']}.safetensors")["frames"] for item in (stock, zero)]
        zeros.append({"id": identifier, "style": case["style"], "text": case["text"],
                      "zero_pcm_exact": stock["waveform_sha256"] == zero["waveform_sha256"],
                      "zero_frames_exact": torch.equal(*controls)})
    if not all(zero["zero_pcm_exact"] and zero["zero_frames_exact"] for zero in zeros):
        raise ValueError("Zero native advance must keep stock waveform and frames")
    target = args.out / "summary.json"
    write_json(target, {"scope": "Exact repeated native advance and fixed acoustic commands",
                        "planned": len(rows), "completed": len(rows), "replay_exact": len(rows), "rows": rows})
    write_json(args.out / "zero-identity.json", {"capture_sha256": digest(target), "rows": zeros})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for callback, paths, hashes in (
            (capture, ("terminal", "fit"), ("stock-source", "fit", "registration")),
            (apply, ("capture", "spectral"), ("capture", "source", "stock-score", "spectral"))):
        parser = modes.add_parser(callback.__name__)
        for name in (*paths, "stock", "audit", "model", "upstream", "out"):
            parser.add_argument(f"--{name}", type=Path, required=True)
        for name in (*hashes, "audit"):
            parser.add_argument(f"--{name}-sha256", required=True)
        parser.add_argument("--gpu", required=True)
        parser.add_argument("--memory-mib", type=int, required=True)
        if callback is capture:
            parser.add_argument("--changed-strong-only", action="store_true")
        parser.set_defaults(run=callback)
    args = cli.parse_args()
    args.run(args)
