"""Render free native speech from a pinned advance-only cadence checkpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path

from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from probe_native_cadence import STRENGTHS, panel
from training_suite.training.sophon_voice.advance import MAX_TILT, controls_digest
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets
from training_suite.training.sophon_voice.pause_advance import pause_tilts_digest


ARMS = {"stock": 0., "matched": 0., **STRENGTHS}
SEED = 20261211


def read_cases(args):
    cases = panel(args)
    if args.one_case_per_script:
        seen = {}
        for key, case in cases.items():
            seen.setdefault(case["script"], key)
        cases = {key: cases[key] for key in seen.values()}
    learned = read_pinned(args.advance_fit, args.advance_fit_sha256)
    timing = read_pinned(args.fit, args.fit_sha256)
    stock = read_pinned(args.stock, args.stock_sha256)
    if (not learned["selected"] or learned["max_tilt"] != MAX_TILT or learned["audit_sha256"] != args.audit_sha256
            or learned["registration_sha256"] != timing["registration_sha256"]):
        raise ValueError("Free cadence generation requires the screened fit and unchanged original split")
    original = {row["id"]: (row["language"], row["tagged_text"]) for row in stock["rows"]}
    for case in cases.values():
        case["language"], case["text"] = original[case["native"]]
    return cases, learned


def render(args):
    cases, learned = read_cases(args)
    checkpoint = args.advance_fit.with_name("advance.safetensors")
    if digest(checkpoint) != learned["selected"]["sha256"]:
        raise ValueError("Native advance checkpoint digest changed")
    weights = load_file(checkpoint)
    if set(weights) != set(learned["styles"]):
        raise ValueError("Checkpoint omitted a voice style")
    audit = read_pinned(args.audit, args.audit_sha256)
    if (audit["conditioning"]["sha256"] != learned["voice_sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Native voice, source or model differs from the advance fit")
    verify_speech_assets(args.model, audit)
    controls = ({key: weights[case["style"]] * ARMS[args.arm] for key, case in cases.items()}
                if args.arm != "stock" else None)
    pause_fit = None
    pause_tilts = None
    if args.pause_fit and controls is not None:
        pause_fit = read_pinned(args.pause_fit, args.pause_fit_sha256)
        if pause_fit["registration_sha256"] != learned["registration_sha256"]:
            raise ValueError("Pause classifier does not use the registered cadence training split")
        pause_tilts = {key: min(MAX_TILT, max(-MAX_TILT, -ARMS[args.arm] * case["amounts"]["gap"]))
                       for key, case in cases.items()}
        # Isolate the pause response from the previously scored lexical control.
        for weight in controls.values():
            weight.zero_()
    lookahead = learned.get("terminal_lookahead")
    identity = {"arm": args.arm, "strength": ARMS[args.arm], "scope": "Free native cadence generation",
                "checkpoint_sha256": learned["selected"]["sha256"], "voice_sha256": learned["voice_sha256"],
                "audit_sha256": args.audit_sha256, "advance_fit_sha256": args.advance_fit_sha256,
                "advance_controls_sha256": controls_digest(controls) if controls is not None else None}
    if args.pause_fit:
        identity["pause_fit_sha256"] = args.pause_fit_sha256
        identity["pause_tilts_sha256"] = pause_tilts_digest(pause_tilts) if pause_tilts is not None else None
        identity["pause_response"] = args.pause_response
    os.environ.update(E2V2_OUT_GAIN="0.5", S220_EVTOK="1", E2V2_KVC="1", S220_E2B_ALL="1", S220_HIFT_FOLD="1")
    panel_rows = [[key, case["language"], case["text"]] for key, case in cases.items()]
    capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out / args.arm, panel=panel_rows,
                    seed=SEED, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
                    max_audio_hours=2., track_cursors=True, advance_controls=controls, advance_lookahead=lookahead,
                    independent_render_phase=lookahead is not None, track_advance=args.trace_advance,
                    restore_advance_phase=args.restore_advance_phase, pause_fit=pause_fit, pause_tilts=pause_tilts)


def merge(args):
    cases, learned = read_cases(args)
    receipts = {}
    for arm, strength in ARMS.items():
        location = args.out / arm
        manifest, source = location / "summary.json", location / "source.json"
        manifest_pin, source_pin = digest(manifest), digest(source)
        summary, capture = read_pinned(manifest, manifest_pin), read_pinned(source, source_pin)
        if (summary["completed"] != len(cases) or summary["replay_exact"] != len(cases)
                or capture["seed"] != SEED or capture["arm"] != arm or capture["strength"] != strength
                or capture["advance_fit_sha256"] != args.advance_fit_sha256
                or capture["voice_sha256"] != learned["voice_sha256"]
                or capture.get("terminal_lookahead") != learned.get("terminal_lookahead")
                or capture.get("independent_render_phase", False) != (learned.get("terminal_lookahead") is not None)
                or capture.get("restore_advance_phase", False) != args.restore_advance_phase
                or capture.get("pause_fit_sha256") != args.pause_fit_sha256
                or (args.pause_fit and capture.get("pause_response", "tilt") != args.pause_response)
                or capture["checkpoint_sha256"] != learned["selected"]["sha256"]):
            raise ValueError(f"Missing or changed free-generation evidence: {arm}")
        rows = {row["id"]: row for row in summary["rows"]}
        if rows.keys() != cases.keys():
            raise ValueError("Advance render missed a registered case")
        for key, case in cases.items():
            row = rows[key]
            name = f"{arm}/{key}.wav"
            if (case["text"] != row["tagged_text"] or case["language"] != row["language"]
                    or digest(args.out / name) != row["waveform_sha256"]):
                raise ValueError("Advance render changed its original text or waveform binding")
            case.setdefault("arms", {})[arm] = {"file": name, "sha256": row["waveform_sha256"],
                                                "samples": row["replay_samples"]}
            if args.pause_fit:
                case["arms"][arm]["pause_applied_frames"] = len(row.get("pause_applied_frames", ()))
        receipts[arm] = {"summary_sha256": manifest_pin, "source_sha256": source_pin}
    exact_zero = sum(case["arms"]["stock"]["sha256"] == case["arms"]["matched"]["sha256"] for case in cases.values())
    if exact_zero != len(cases):
        raise ValueError(f"Only {exact_zero}/{len(cases)} zero-strength waveforms matched the native path")
    write_json(args.out / "renders.json", {"scope": "Free original Talker generation with native advance-only cadence.",
                                           "source_sha256": digest(Path(__file__)), "advance_fit_sha256": args.advance_fit_sha256,
                                           "voice_sha256": learned["voice_sha256"], "exact_zero": exact_zero,
                                           "terminal_lookahead": learned.get("terminal_lookahead"),
                                           "restore_advance_phase": args.restore_advance_phase,
                                           "pause_fit_sha256": args.pause_fit_sha256,
                                           "pause_response": args.pause_response if args.pause_fit else None,
                                           "capture_receipts": receipts, "cases": cases})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler in (("render", render), ("merge", merge)):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        for source in ("advance-fit", "fit", "registration", "anchors", "stock", "out"):
            sub.add_argument(f"--{source}", type=Path, required=True)
        for source in ("advance-fit", "fit", "stock", "audit"):
            sub.add_argument(f"--{source}-sha256", required=True)
        sub.add_argument("--one-case-per-script", action="store_true")
        sub.add_argument("--restore-advance-phase", action="store_true")
        sub.add_argument("--pause-fit", type=Path, help="Fit on original native previous-frame pause supervision")
        sub.add_argument("--pause-fit-sha256")
        sub.add_argument("--pause-response", choices=("tilt", "progress"), default="tilt")
        if name == "render":
            for source in ("model", "upstream", "audit"):
                sub.add_argument(f"--{source}", type=Path, required=True)
            sub.add_argument("--arm", required=True, choices=ARMS)
            sub.add_argument("--gpu", required=True)
            sub.add_argument("--memory-mib", required=True, type=int)
            sub.add_argument("--trace-advance", action="store_true")
    args = cli.parse_args()
    if bool(args.pause_fit) != bool(args.pause_fit_sha256) or (args.pause_fit and not args.restore_advance_phase):
        cli.error("Pause isolation requires a classifier digest and native ending protection")
    if args.pause_response != "tilt" and not args.pause_fit:
        cli.error("Progress scaling requires the frozen pause classifier")
    args.handler(args)
