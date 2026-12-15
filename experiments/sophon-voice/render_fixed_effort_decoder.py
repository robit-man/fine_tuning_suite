"""Replay a fitted affect control through the original fixed-frame Talker path."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_fixed_effort_mels import load_fit
from fit_fixed_effort_decoder import KNOTS, transform
from native_delivery_pitch import load_engine
from search_native_effort import BASELINE, read_asset
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


CANDIDATE = "fixed-frame"


def pitch_range_targets(fit):
    targets = {}
    for style, axes in fit["styles"].items():
        axis = axes["pitch_range_log_ratio"]
        if axis["passed"] is True:
            if not all(row["robust_passed"] is True for row in axis["folds"].values()) or not isfinite(axis["target"]):
                raise ValueError("Pitch range control needs a finite target verified on every omitted reader")
            targets[style] = axis["target"]
    if not targets:
        raise ValueError("The pitch range calibration contains no qualifying affect")
    return targets


def prepare(args):
    plan, source, takes, _ = load_fit(args.parent, args.anchors / "fit-evidence.json", args.parent_sha256)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    registered = read_pinned(args.source / "registration.json", fit["registration_sha256"])
    pitch_targets = pitch_range_targets(fit) if args.pitch_range else None
    guarded_pitch = args.pitch_on_guarded
    if guarded_pitch and not args.pitch_range:
        raise ValueError("Guarded pitch replay requires a qualified pitch-range fit")
    styles = list(pitch_targets) if args.pitch_range else fit["selected_styles"]
    checkpoint = args.fit_sha256 if args.pitch_range else digest(args.fit / "control.safetensors")
    if (not styles or set(styles) - set(plan["styles"]) or registered["fit_evidence_sha256"] != args.parent_sha256
            or (not args.pitch_range and checkpoint != fit["checkpoint_sha256"])):
        raise ValueError("Use the selected control on the complete registered fitting panel")
    cases, jobs, original = [], {}, set()
    for row in plan["cases"]:
        if row["style"] not in styles:
            continue
        stock = row["stock"]
        original.update((stock, *row["arms"][BASELINE].values()))
        zero = f"fixed-zero-{stock}"
        jobs[zero] = {"stock": stock, "strength": 0, "style": None}
        candidate = {}
        for grade in plan["strengths"]:
            key = f"fixed-{row['style']}-{stock}-{grade}"
            if key in jobs:
                raise ValueError("The same style and neutral take appeared twice in the fitting panel")
            anchor = row["arms"][BASELINE][str(grade)] if guarded_pitch else stock
            jobs[key] = {"stock": anchor, "strength": grade, "style": row["style"]}
            candidate[str(grade)] = key
        cases.append({**row, "zero": zero, "arms": {BASELINE: row["arms"][BASELINE], CANDIDATE: candidate}})
    args.out.mkdir(mode=0o700)
    protection = Path(__file__).with_name("protect_native_affect_phones.py")
    pitch_source = Path(__file__).with_name("native_affect_pitch_range.py")
    write_json(args.out / "search.json", {
        "scope": ("Fixed-frame affect pitch-range fitting on the pinned default Talker clone" if args.pitch_range
                  else "Fixed-frame learned affect fitting on the pinned default Talker clone"),
        "parent_evidence_sha256": args.parent_sha256, "decoder_fit_sha256": args.fit_sha256,
        "checkpoint_sha256": checkpoint, "voice_sha256": source["voice_sha256"],
        "optimizer_validation_audio_opened": False, "fitting_duration_guard": True,
        "styles": styles, "all_registered_styles": plan["styles"], "strengths": plan["strengths"],
        "proposals": [BASELINE, CANDIDATE], "selection": plan["selection"], "inputs": plan["inputs"],
        "cases": cases, "native_replay_jobs": jobs, "original": sorted(original),
        "trials": {key: {"waveform_sha256": takes[key]["waveform_sha256"]} for key in sorted(original)} | jobs,
        **({"phonetic_protection_sha256": digest(protection)} if args.voiced_protection else {}),
        **({"pitch_targets": pitch_targets, "pitch_runtime_sha256": digest(pitch_source)} if args.pitch_range else {}),
        **({"pitch_reference": BASELINE} if guarded_pitch else {}),
    })


def packet_control(native, strength, weights):
    if not strength:
        return native
    transformed = None

    def vocode(hift, windows):
        nonlocal transformed
        render = windows[0][0]
        if any(item[0] is not render for item in windows):
            raise ValueError("A fixed decoder control needs a distinct buffer for each utterance")
        stock = render.mel_cum
        offset = 0 if transformed is None else transformed.shape[-1]
        if offset > stock.shape[-1]:
            raise ValueError("The original decoder packet clock ran backwards")
        block = transform(stock[0, :, offset:], weights, strength)[None]
        transformed = block if transformed is None else torch.cat((transformed, block), dim=-1)
        render.mel_cum = transformed
        try:
            return native(hift, windows)
        finally:
            render.mel_cum = stock

    return vocode


def decoder_weights(path, search):
    if digest(path) != search["checkpoint_sha256"]:
        raise ValueError("The learned style control changed")
    raw = load_file(path, device="cuda")
    shapes = {"center": (KNOTS,), "scale": (KNOTS,), "coefficients": (KNOTS + 1, KNOTS), "activity_floor": ()}
    profiles = {style: {key: raw[f"{style}.{key}"] for key in shapes} for style in search["styles"]}
    for profile in profiles.values():
        if any(tensor.shape != shapes[key] or not torch.isfinite(tensor).all() for key, tensor in profile.items()):
            raise ValueError("The selected acoustic residual has invalid shape or values")
        if (profile["scale"] <= 0).any():
            raise ValueError("The acoustic feature scale must be positive")
    return profiles


def render(args):
    search = read_pinned(args.out / "search.json", args.search_sha256)
    plan, source, takes, _ = load_fit(args.parent, args.anchors / "fit-evidence.json", search["parent_evidence_sha256"])
    audit = read_asset(plan["inputs"]["audit"])
    if (audit["conditioning"]["sha256"] != source["voice_sha256"] or source["voice_sha256"] != search["voice_sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("The Talker source or conditioning voice changed")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use exactly the reserved native replay GPU")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The renderer needs a valid scoped memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    torch.manual_seed(source["seed"])
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    if pitch_pin := search.get("pitch_runtime_sha256"):
        pitch_source = Path(__file__).with_name("native_affect_pitch_range.py")
        fit = read_pinned(args.fit / "fit.json", search["checkpoint_sha256"])
        profiles = pitch_range_targets(fit)
        if digest(pitch_source) != pitch_pin or profiles != search["pitch_targets"]:
            raise ValueError("The fitted pitch control or its native implementation changed")
        from native_affect_pitch_range import pitch_range_vocoder

        control_for_packet = pitch_range_vocoder
    else:
        profiles = decoder_weights(args.fit / "control.safetensors", search)
        control_for_packet = packet_control
    if protection_pin := search.get("phonetic_protection_sha256"):
        protection = Path(__file__).with_name("protect_native_affect_phones.py")
        if digest(protection) != protection_pin:
            raise ValueError("The original excitation protection implementation changed")
        from protect_native_affect_phones import protected_packet_control

        control_for_packet = protected_packet_control
    root = args.out / "render"
    root.mkdir(mode=0o700)
    write_json(root / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    origin = args.parent / "plan/render"
    rows = []
    guarded_anchors = {}
    if search.get("pitch_reference") == BASELINE:
        guarded_anchors = {key: row["arms"][BASELINE][strength] for row in search["cases"]
                           for strength, key in row["arms"][CANDIDATE].items()}
        if not search.get("pitch_runtime_sha256") or any(search["native_replay_jobs"][key]["stock"] != source_key
                                                        for key, source_key in guarded_anchors.items()):
            raise ValueError("Composed pitch must use its exact matching guarded Talker frame capture")
    for key in search["original"]:
        original = takes[key]
        path = origin / f"{key}.wav"
        if (digest(path) != search["trials"][key]["waveform_sha256"] or not original["native_replay_exact"]
                or original["waveform_sha256"] != original["replay_sha256"]):
            raise ValueError(f"Archived guarded or neutral replay has changed for {key}")
        os.link(path, root / path.name)
        rows.append(original)
    jobs = search["native_replay_jobs"]
    frames_cache = {}
    for number, (key, job) in enumerate(jobs.items(), 1):
        stock = job["stock"]
        take = takes[stock]
        if stock not in frames_cache:
            path = origin / f"{stock}.safetensors"
            if digest(path) != take["latent_sha256"] or (key not in guarded_anchors
                                                        and plan["trials"][stock]["condition_sha256"] is not None):
                raise ValueError("A learned decoder take would change its registered original Talker frames")
            frames_cache[stock] = load_file(path, device="cuda")["frames"]
        frames = frames_cache[stock]
        if list(frames.shape) != take["latent_shape"]:
            raise ValueError("Fixed-frame geometry changed from the capture")
        outputs = []
        for _ in range(2):
            torch.manual_seed(plan["seeds"][stock])
            control = control_for_packet(engine.EN._hift_batch, job["strength"] / 100, profiles.get(job["style"]))
            outputs.append(replay_latents(core, engine, take["language"], frames, take["native_adapter_plans"],
                                          take["native_decoder_batches"], vocode=control))
        pcm, repeat = outputs
        if not pcm or pcm != repeat or len(pcm) != take["replay_samples"] * 2:
            raise RuntimeError(f"Original waveform repetition or fixed sample count changed for {key}")
        file = root / f"{key}.wav"
        _wav(file, pcm)
        pin = digest(file)
        if not job["strength"] and pin != take["waveform_sha256"]:
            raise RuntimeError(f"Zero strength changed original PCM for {key}")
        original = {field: value for field, value in take.items() if field != "native_stats"}
        rows.append({**original, "id": key, "waveform_sha256": pin, "replay_sha256": pin,
                     "fixed_stock": stock, "pcm_sha256": sha256(pcm).hexdigest()})
        print(f"Fixed affect waveform {number}/{len(jobs)} {key}", flush=True)
    if {row["id"] for row in rows} != search["trials"].keys():
        raise ValueError("The render did not cover the frozen matching pairs")
    write_json(root / "summary.json", {"planned": len(search["trials"]), "completed": len(rows),
                                       "replay_exact": len(rows), "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    planning = commands.add_parser("prepare")
    rendering = commands.add_parser("render")
    for command in (planning, rendering):
        for name in ("parent", "anchors", "fit", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    planning.add_argument("--source", type=Path, required=True)
    planning.add_argument("--parent-sha256", required=True)
    planning.add_argument("--fit-sha256", required=True)
    mode = planning.add_mutually_exclusive_group()
    mode.add_argument("--voiced-protection", action="store_true", help="Preserve original excitation and unvoiced transitions")
    mode.add_argument("--pitch-range", action="store_true", help="Change only the original voiced excitation range")
    planning.add_argument("--pitch-on-guarded", action="store_true", help="Apply a fitted range change to the matched guarded frame capture")
    planning.set_defaults(run=prepare)
    rendering.add_argument("--search-sha256", required=True)
    rendering.add_argument("--upstream", type=Path, required=True)
    rendering.add_argument("--model", type=Path, required=True)
    rendering.add_argument("--gpu", required=True)
    rendering.add_argument("--memory-mib", type=int, required=True)
    rendering.set_defaults(run=render)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
