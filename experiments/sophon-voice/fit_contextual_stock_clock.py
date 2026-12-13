"""Fit word-local pronunciation targets on the original Talker frame clock."""

from argparse import ArgumentParser
from collections import defaultdict
import importlib
import json
import os
from pathlib import Path
import sys

from safetensors.torch import load_file, save
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_contextual_codec_targets import load_panel, metrics
from fit_shared_talker import verify_capture_model
from fit_talker_code_targets import emit, fit
from prepare_talker_codec_alignment import emitted_codes
from replay_saved_talker_frames import prime_renderer
from training_suite.training.sophon_voice.analysis_encoder import _atomic, native_scale
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


ARM = "word-local"


def load_experiment(args):
    training = read_pinned(args.registration, args.registration_sha256)
    clock = read_pinned(args.clock, args.clock_sha256)
    inputs = training["inputs"]
    args.selection = Path(inputs["contextual"]["path"])
    args.selection_sha256 = inputs["contextual"]["sha256"]
    args.audit = Path(inputs["audit"]["path"])
    args.audit_sha256 = inputs["audit"]["sha256"]
    args.audit_data = read_pinned(args.audit, args.audit_sha256)
    args.native = args.selection.parent / "latent"
    source = read_pinned(args.native / "source.json", args.native_source_sha256)
    cases, native = load_panel(args)
    if (source["decoder_steps"] != 2 or source["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or source["sample_rate_hz"] != 24000 or clock["training_registration_sha256"] != args.registration_sha256
            or clock["original_native_capture_sha256"] != args.native_summary_sha256):
        raise ValueError("Word-local optimization requires the original pinned frame schedule and training split")

    eligible = set(training["partitions"]["train"])
    by_id = {row["id"]: row for row in clock["recordings"]}
    if len(by_id) != len(clock["recordings"]) or by_id.keys() != eligible:
        raise ValueError("The word clock must cover exactly the registered training recordings")
    groups = defaultdict(list)
    for index, (case, row) in enumerate(zip(cases, native, strict=True)):
        if case["id"] not in eligible:
            continue
        timing = by_id[case["id"]]
        frames = row["latent_shape"][0]
        codes = emitted_codes(frames)
        positions = timing["stock_focus_codes"]
        if (timing["stock_frames"] != frames or timing["stock_codes"] != codes
                or codes * 960 != row["replay_samples"] or timing["stock_audio_sha256"] != row["waveform_sha256"]
                or timing["human_focus_codes"] != case["word_code_indices"]
                or timing["focus"] != case["focus"] or timing["role"] != case["role"]
                or positions != sorted(set(positions)) or (positions and not 0 <= positions[0] <= positions[-1] < codes)):
            raise ValueError(f"Original clock or paired code target changed for {case['id']}")
        groups[case["reader"], case["focus"]].append((index, case, row, timing))
    if any(len(pair) != 2 for pair in groups.values()) or sum(map(len, groups.values())) != len(eligible):
        raise ValueError("Training contrasts must contain both readings for each reader and word")
    selected, excluded = [], []
    for pair in groups.values():
        if all(item[3]["status"] == "aligned" and item[3]["stock_focus_codes"] for item in pair):
            selected.extend(pair)
        else:
            excluded.append([item[1]["id"] for item in pair])
    if not selected or (len(selected) // 2, len(groups)) != (clock["complete_pairs"], clock["total_pairs"]):
        raise ValueError("Complete target contrasts do not match the timing preflight")
    return source, sorted(selected), excluded


def mapped_focus_codes(anchor, timing, code_labels, stock_codes):
    """Map human word code centers to the registered native word interval."""
    positions = torch.as_tensor(timing["stock_focus_codes"], device=anchor.device)
    human = code_labels[timing["human_focus_codes"]]
    indices = torch.arange(len(positions), device=anchor.device)
    centers = (2 * indices + 1) * len(human) // (2 * len(positions))
    target = stock_codes.clone()
    target[positions] = human[centers]
    focus = torch.zeros_like(target, dtype=torch.bool)
    focus[positions] = True
    slots = torch.arange(4 * len(anchor), device=anchor.device)
    frames = slots[slots % 26 != 25][positions] // 4
    edit = torch.zeros(len(anchor), dtype=torch.bool, device=anchor.device)
    edit[frames] = True
    return target, focus, edit


def fit_frames(args, records, contract):
    _, scale = native_scale(args.model / "talker220/model.safetensors", args.audit_data)
    scale = scale.cuda()
    adapter = _load_adapter(args.upstream, args.model / "e2/config.json", args.model / "e2/model.safetensors",
                            args.audit_data, torch.device("cuda"))
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    manifest = args.out / "contract.json"
    if args.resume:
        if json.loads(manifest.read_bytes()) != contract:
            raise ValueError("Resume requires the exact original word-local fit contract")
    else:
        write_json(manifest, contract)
    (args.out / "ready").touch()
    rows = []
    for number, (_, case, native, timing) in enumerate(records, 1):
        key = case["id"]
        receipt = args.out / f"{key}.json"
        file = args.out / f"{key}-{ARM}.safetensors"
        if receipt.is_file():
            row = json.loads(receipt.read_bytes())
            if row["id"] != key or row["arms"][ARM]["sha256"] != digest(file):
                raise ValueError(f"Resume found a changed fitted record for {key}")
        else:
            anchor = load_file(args.native / f"{key}.safetensors", device="cuda")["frames"].float()
            labels = load_file(case["codec_file"], device="cuda")["speech_token"].flatten().long()
            positions = timing["human_focus_codes"]
            if (list(anchor.shape) != native["latent_shape"] or len(labels) != case["code_count"]
                    or not positions or not 0 <= min(positions) <= max(positions) < len(labels)
                    or not torch.isfinite(anchor).all()
                    or labels.min() < 0 or labels.max() >= adapter.emb.num_embeddings):
                raise ValueError(f"Invalid frozen word frames or human codes for {key}")
            with torch.no_grad():
                native_logits, _, native_detail = emit(adapter, anchor, timing["stock_codes"])
                native_codes = native_logits.argmax(dim=-1)
            target, focus, edit = mapped_focus_codes(anchor, timing, labels, native_codes)
            weights = torch.ones_like(target, dtype=torch.float32)
            weights[focus] = args.word_weight
            protection = ~focus if args.protect_context else None
            fitted = fit(adapter, anchor, scale, target, native_detail, args.steps, args.rate,
                         .15 if args.protect_context else 0., code_weights=weights, frame_mask=edit,
                         protected_codes=protection)
            if not torch.equal(fitted[~edit], anchor[~edit]):
                raise RuntimeError(f"Fit changed frames outside the original word clock for {key}")
            _atomic(file, lambda stream: stream.write(save({"frames": fitted.cpu().contiguous()})))
            fitted_metrics = metrics(adapter, fitted, target, focus)
            if args.protect_context and fitted_metrics["outside_code_exact"] != fitted_metrics["outside_codes"]:
                raise RuntimeError(f"Protected fit changed original surrounding speech codes for {key}")
            row = {"id": key, "focus": case["focus"], "role": case["role"], "editable_frames": int(edit.sum()),
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
                   "native_target_metrics": metrics(adapter, anchor, target, focus),
                   "arms": {ARM: {"file": file.name, "sha256": digest(file), "frames": len(fitted),
                                  **fitted_metrics}}}
            _atomic(receipt, lambda stream: stream.write((json.dumps(row, allow_nan=False) + "\n").encode()))
        rows.append(row)
        result = row["arms"][ARM]
        print(f"{number}/{len(records)} {key} focused {result['focus_code_exact']}/{result['focus_codes']}, "
              f"surrounding {result['outside_code_exact']}/{result['outside_codes']}", flush=True)
    summary = {**contract, "rows": rows, "peak_reserved_mib": max(row["peak_reserved_mib"] for row in rows)}
    output = args.out / "summary.json"
    if not output.exists():
        write_json(output, summary)
    elif json.loads(output.read_bytes()) != summary:
        raise ValueError("Existing fitted summary differs on resume")


def render_frames(args, source, records, contract):
    fitted = read_pinned(args.fit / "summary.json", args.fit_summary_sha256)
    if any(fitted.get(key) != value for key, value in contract.items()):
        raise ValueError("The renderer received a different fitting contract")
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(source["seed"])
    core = prime_renderer(engine)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    try:
        for number, ((index, case, native, _), target) in enumerate(zip(records, fitted["rows"], strict=True), 1):
            key = case["id"]
            info = target["arms"][ARM]
            overlay = args.fit / info["file"]
            if key != target["id"] or info["file"] != f"{key}-{ARM}.safetensors" or digest(overlay) != info["sha256"]:
                raise ValueError(f"Fitted frame lineage changed for {key}")
            files = {"stock": args.native / f"{key}.safetensors", ARM: overlay}
            comparisons = {}
            for arm, path in files.items():
                frames = load_file(path, device="cuda")["frames"]
                if list(frames.shape) != native["latent_shape"]:
                    raise ValueError(f"Original waveform schedule changed for {key}/{arm}")
                torch.manual_seed(source["seed"] + index)
                pcm = replay_latents(core, engine, native["language"], frames, native["native_adapter_plans"],
                                     native["native_decoder_batches"])
                wav = args.out / f"{key}-{arm}.wav"
                _wav(wav, pcm)
                checksum = digest(wav)
                if (len(pcm) != 2 * native["replay_samples"]
                        or (arm == "stock" and checksum != native["waveform_sha256"])):
                    raise RuntimeError(f"Original PCM or output length changed for {key}/{arm}")
                comparisons[arm] = {"file": wav.name, "sha256": checksum, "samples": len(pcm) // 2}
            rows.append({"id": key, "reference": case["reference"], "arms": comparisons})
            print(f"{number}/{len(records)} {key} exact native stock and matched word-local render", flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {**contract, "fit_summary_sha256": args.fit_summary_sha256, "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "fit", "render"))
    for name in ("registration", "clock", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "clock-sha256", "native-source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--fit-summary-sha256")
    parser.add_argument("--gpu")
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rate", type=float, default=.055)
    parser.add_argument("--word-weight", type=float, default=4.)
    parser.add_argument("--protect-context", action="store_true",
                        help="Prefer original surrounding codes and preserve their acoustic residual")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.phase == "render" and not (args.fit and args.fit_summary_sha256)
            or args.resume and args.phase != "fit" or not (1 <= args.steps <= 120 and 0 < args.rate <= .2
                                                            and 1 < args.word_weight <= 16)):
        parser.error("Invalid phase inputs or word-local fitting settings")
    source, records, excluded = load_experiment(args)
    contract = {
        "scope": "Training-only inverse fit that preserves native frame count and outside-word frames",
        "registration_sha256": args.registration_sha256, "clock_sha256": args.clock_sha256,
        "selection_path": str(args.selection), "selection_sha256": args.selection_sha256,
        "native_summary_sha256": args.native_summary_sha256,
        "native_source_sha256": args.native_source_sha256, "audit_sha256": args.audit_sha256,
        "script_sha256": digest(Path(__file__)), "optimizer_sha256": digest(Path(__file__).with_name("fit_talker_code_targets.py")),
        "steps": args.steps, "rate": args.rate, "word_weight": args.word_weight,
        "planned_recordings": [case["id"] for _, case, _, _ in records], "excluded_pairs": excluded,
    }
    if args.protect_context:
        contract["context_protection"] = {"outside_code_errors": 0, "outside_residual_weight": .15}
    if args.phase == "register":
        write_json(args.out, contract)
        return
    if not args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("Word-local fits and renders require exactly the broker-scoped device")
    if not args.memory_mib or not 0 < args.memory_mib * 1024**2 <= torch.cuda.get_device_properties(0).total_memory:
        raise ValueError("The allocator limit must fit the leased GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    if _verified_sources(args.upstream, args.audit_data["source_revision"]) != args.audit_data["upstream_sources"]:
        raise ValueError("The original native engine differs from the pinned audit")
    verify_capture_model(args.model, args.audit_data, None)
    if args.phase == "fit":
        fit_frames(args, records, contract)
    else:
        render_frames(args, source, records, contract)


if __name__ == "__main__":
    main()
