"""Acquire and replay protected fixed-frame controls on the unopened optimizer panel."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_affect_references import capture_registered
from fit_waveform_vocal_effort import FEATURES, decode, features
from native_delivery_pitch import load_engine
from prepare_fresh_native_effort import asset, checked_inventory
from protect_native_affect_phones import protected_packet_control
from render_fixed_effort_decoder import decoder_weights
from search_native_effort import BASELINE, PARAMETERS, SELECTION, VALIDATION_CANDIDATE, checkpoint, read_asset, write_trial_plan
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def authorization(path, pin):
    access = read_pinned(path, pin)
    metadata = read_asset(access["metadata"])
    fitting = read_asset(metadata["search"])
    decision = read_asset(access["fitting_decision"])
    protection = Path(__file__).with_name("protect_native_affect_phones.py")
    if (access["optimizer_audio_opened"] is not False or access["reservation"] != metadata["reservation"]
            or access["cases"] != metadata["cases"] or access["readers"] != metadata["readers"]
            or decision["search_sha256"] != metadata["search"]["sha256"] or not access["styles"]
            or access["styles"] != decision["updated_styles"] or len(set(access["styles"])) != len(access["styles"])
            or fitting["selection"] != SELECTION or fitting.get("phonetic_protection_sha256") != digest(protection)
            or fitting["checkpoint_sha256"] != access["decoder_checkpoint"]["sha256"]
            or digest(Path(access["decoder_checkpoint"]["path"])) != fitting["checkpoint_sha256"]):
        raise ValueError("Only the original excitation-protected fitting winner may open this optimizer panel")
    reservation = read_asset(access["reservation"])
    prior = read_asset(metadata["parent"])
    cases = checked_inventory(reservation, read_asset(metadata["registry"]), read_asset(metadata["independent"]), prior["styles"])
    if len(cases) != metadata["cases"] or {row["speaker"] for row in cases.values()} != set(access["readers"]):
        raise ValueError("The optimizer cohort changed after it was reserved")
    return access, reservation, cases, fitting


def acquire(args):
    access, reservation, cases, _ = authorization(args.access, args.access_sha256)
    args.root.mkdir(mode=0o700)
    (args.root / "human").mkdir(mode=0o700)
    capture_registered(args.root, cases, reservation["revision"], ["neutral", *access["styles"]], args.access_sha256,
                       "fixed-frame-fresh-optimizer")


@torch.no_grad()
def plan(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Plan fresh optimizer measurements in explicit CPU scope")
    torch.set_num_threads(1)
    access, _, cases, fitting = authorization(args.access, args.access_sha256)
    human_path = args.root / "human/audio.json"
    human = read_pinned(human_path, args.human_sha256)
    styles = access["styles"]
    required = {(key, style) for key in cases for style in ("neutral", *styles)}
    recordings = {(row["case"], row["style"]): row for row in human["audio"]}
    if (human["input_registration_sha256"] != args.access_sha256 or recordings.keys() != required
            or len(recordings) != len(human["audio"])):
        raise ValueError("Score every authorized fresh human reading once")
    calibration = read_asset(access["calibration"])
    if calibration["features"] != list(FEATURES):
        raise ValueError("Native effort coordinates changed")
    coefficients = torch.tensor(calibration["coefficients"], dtype=torch.float64)
    observations = {}
    for (key, style), row in recordings.items():
        take = args.root / "human/pcm" / f"{key}-{style}.wav"
        case = cases[key]
        if (row["file"] != f"pcm/{take.name}" or digest(take) != row["sha256"]
                or row["script_sha256"] != case["script_sha256"] or row["speaker"] != case["speaker"]):
            raise ValueError("An original held take changed")
        observations[key, style] = float(features(decode(take.read_bytes())) @ coefficients)
    examples = [({"case": f"{key}-{style}", "style": style, "actor": case["speaker"],
                  "script_sha256": case["script_sha256"],
                  "waveform_effort_delta_db": observations[key, style] - observations[key, "neutral"]}, case)
                for key, case in cases.items() for style in styles]
    guarded = read_asset(access["guarded"])
    tensors = checkpoint(Path(access["guarded"]["path"]), guarded, read_asset(access["audit"]))
    profile = {BASELINE: tuple(tensors[kind][[guarded["styles"].index(style) for style in styles]] for kind in PARAMETERS)}
    inputs = {key: access[key] for key in ("audit", "calibration", "guarded", "decoder_checkpoint")}
    inputs.update(authorized_access=asset(args.access, args.access_sha256), human_audio=asset(human_path, args.human_sha256))
    base = args.root / "baseline"
    write_trial_plan(base, inputs, profile, styles, examples, len(examples))
    neutral = read_pinned(base / "search.json", digest(base / "search.json"))
    trials, jobs = dict(neutral["trials"]), {}
    full_cases = []
    for row in neutral["cases"]:
        stock = row["stock"]
        zero = f"protected-zero-{stock}"
        jobs[zero] = {"stock": stock, "style": None, "strength": 0}
        candidate = {}
        for strength in neutral["strengths"]:
            key = f"protected-{row['style']}-{stock}-{strength}"
            if key in jobs:
                raise ValueError("One held style and script appeared twice")
            jobs[key] = {"stock": stock, "style": row["style"], "strength": strength}
            candidate[str(strength)] = key
        full_cases.append({**row, "zero": zero, "arms": {**row["arms"], VALIDATION_CANDIDATE: candidate}})
    write_json(args.root / "search.json", {**neutral, "cases": full_cases, "trials": trials | jobs, "native_replay_jobs": jobs,
                                           "scope": "Excitation-protected optimizer validation on fresh scripts and readers",
                                           "phase": "optimizer-validation", "changed_styles": styles,
                                           "chosen_by_style": {style: VALIDATION_CANDIDATE for style in styles},
                                           "optimizer_validation_audio_opened": True,
                                           "proposals": [BASELINE, VALIDATION_CANDIDATE],
                                           "baseline_plan_sha256": digest(base / "search.json"),
                                           "checkpoint_sha256": fitting["checkpoint_sha256"],
                                           "phonetic_protection_sha256": fitting["phonetic_protection_sha256"]})


def render(args):
    search = read_pinned(args.root / "search.json", args.search_sha256)
    base = args.root / "baseline"
    reference = read_pinned(base / "search.json", search["baseline_plan_sha256"])
    audit = read_asset(search["inputs"]["audit"])
    if (search["phase"] != "optimizer-validation" or search["phonetic_protection_sha256"] != digest(Path(__file__).with_name("protect_native_affect_phones.py"))
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Replay the selected protection with the original native Talker")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use the exact brokered native replay GPU")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The protected optimizer needs a scoped memory cap")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    origin = base / "render"
    native = read_pinned(origin / "source.json", args.source_sha256)
    original = read_pinned(origin / "summary.json", args.original_sha256)
    captures = {row["id"]: row for row in original["rows"]}
    if (native["search_sha256"] != search["baseline_plan_sha256"] or native["voice_sha256"] != audit["conditioning"]["sha256"]
            or captures.keys() != reference["trials"].keys() or len(captures) != original["replay_exact"]):
        raise ValueError("The optimizer baseline must cover the full disjoint inventory and original voice")
    torch.manual_seed(native["seed"])
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    profiles = decoder_weights(Path(search["inputs"]["decoder_checkpoint"]["path"]), search)
    out = args.root / "render"
    out.mkdir(mode=0o700)
    write_json(out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows = []
    for key, take in captures.items():
        waveform = origin / f"{key}.wav"
        if (digest(waveform) != take["waveform_sha256"] or take["waveform_sha256"] != take["replay_sha256"]
                or not take["native_replay_exact"]):
            raise ValueError("Original guarded PCM changed")
        os.link(waveform, out / waveform.name)
        rows.append(take)
    jobs = search["native_replay_jobs"]
    frames = {}
    for number, (key, job) in enumerate(jobs.items(), 1):
        stock, style, strength = (job[name] for name in ("stock", "style", "strength"))
        take = captures[stock]
        if stock not in frames:
            path = origin / f"{stock}.safetensors"
            if digest(path) != take["latent_sha256"] or reference["trials"][stock]["condition_sha256"] is not None:
                raise ValueError("The optimizer candidate must use the original neutral Talker frames")
            frames[stock] = load_file(path, device="cuda")["frames"]
            if list(frames[stock].shape) != take["latent_shape"]:
                raise ValueError("The optimizer Talker frame geometry changed")
        samples = []
        for _ in range(2):
            torch.manual_seed(reference["seeds"][stock])
            controller = protected_packet_control(engine.EN._hift_batch, strength / 100, profiles.get(style))
            samples.append(replay_latents(core, engine, take["language"], frames[stock], take["native_adapter_plans"],
                                          take["native_decoder_batches"], vocode=controller))
        pcm, repeated = samples
        if not pcm or pcm != repeated or len(pcm) != take["replay_samples"] * 2:
            raise RuntimeError(f"The fixed decoder did not preserve PCM length or determinism for {key}")
        file = out / f"{key}.wav"
        _wav(file, pcm)
        pin = digest(file)
        if strength == 0 and pin != take["waveform_sha256"]:
            raise RuntimeError("Zero-strength held PCM changed")
        original_fields = {field: value for field, value in take.items() if field != "native_stats"}
        rows.append({**original_fields, "id": key, "waveform_sha256": pin, "replay_sha256": pin, "fixed_stock": stock,
                     "pcm_sha256": sha256(pcm).hexdigest()})
        print(f"Protected optimizer waveform {number}/{len(jobs)} {key}", flush=True)
    if len(rows) != len(search["trials"]) or {row["id"] for row in rows} != search["trials"].keys():
        raise ValueError("All fresh optimizer replay rows must be present")
    write_json(out / "summary.json", {"planned": len(rows), "completed": len(rows), "replay_exact": len(rows), "rows": rows})
    write_json(out / "source.json", {"search_sha256": args.search_sha256, "voice_sha256": audit["conditioning"]["sha256"],
                                     "baseline_render_sha256": args.original_sha256, "decoder_sha256": search["checkpoint_sha256"],
                                     "exact_fixed_lengths": len(jobs), "optimizer_validation": True})


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    capture = subs.add_parser("acquire")
    preparation = subs.add_parser("plan")
    capture.set_defaults(run=acquire)
    preparation.set_defaults(run=plan)
    preparation.add_argument("--human-sha256", required=True)
    for command in (capture, preparation):
        command.add_argument("--access", required=True, type=Path)
        command.add_argument("--access-sha256", required=True)
        command.add_argument("--root", required=True, type=Path)
    synthesis = subs.add_parser("render")
    for name in ("root", "model", "upstream"):
        synthesis.add_argument(f"--{name}", required=True, type=Path)
    for name in ("search", "source", "original"):
        synthesis.add_argument(f"--{name}-sha256", required=True)
    synthesis.add_argument("--gpu", required=True)
    synthesis.add_argument("--memory-mib", type=int, required=True)
    synthesis.set_defaults(run=render)
    args = parser.parse_args(namespace=Namespace())
    args.run(args)


if __name__ == "__main__":
    main()
