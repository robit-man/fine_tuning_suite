"""Fit and render signed cadence through the original Talker advance head."""

from argparse import ArgumentParser
from collections import defaultdict
import importlib
from math import expm1
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import decode
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from prepare_talker_codec_alignment import emitted_codes
from training_suite.training.sophon_voice.advance import controls_digest, expected_advance, terminal_advance_scale, tilt_logits
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest


PACE = ("fast", "slow")
LEVELS = (.5, 1., 1.5)
SEED = 20261215


def approved_model(args):
    audit = read_pinned(args.audit, args.audit_sha256)
    if (_verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1):
        raise ValueError("Use the audited Talker source under its exact GPU lease")
    verify_speech_assets(args.model, audit)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    source = args.upstream.resolve() / "sophon_expressive"
    sys.path.insert(0, str(source))
    spec = importlib.import_module("talker220_model")
    if Path(spec.__file__).resolve() != source / "talker220_model.py":
        raise ValueError("Compact execution requires the audited native Talker checkout")
    use_host_embeddings(spec)
    keep_graph_weights_in_native_precision(spec, decoder=True)
    return audit, spec


def word_weights(edges, start, stop):
    """Weight native cursor transitions by the spoken interval's overlap with each frame."""
    return (np.minimum(edges[1:], stop) - np.maximum(edges[:-1], start)).clip(min=0) / np.diff(edges)


def encode(path, captured, records, model, spec):
    if digest(path) != captured["latent_sha256"]:
        raise ValueError("The original native frames changed")
    latent = load_file(path, device="cuda")
    clock = captured["text_alignment"]
    cursors = clock["pre_step_cursors"]
    frames = latent["frames"]
    if len(cursors) != len(frames) or not captured["native_replay_exact"]:
        raise ValueError("The exact recorded waveform and cursor are required")
    with torch.no_grad():
        output, cursor = decode(model, spec, frames, latent["text_memory"], clock, cursors, latent.get("text_condition"))
    hidden = output.hidden[0, :-1].float()
    logits = output.advance_logits[0, :-1].float()
    terminal = terminal_advance_scale(cursor[:-1], len(clock["token_ids"]), spec.LA)
    base = expected_advance(logits)
    edges = np.asarray([.04 * emitted_codes(frame) for frame in range(len(frames) + 1)])
    progress = np.diff(fractional_clock(captured))
    result = {}
    for pace, words in records.items():
        weights, desired = [], []
        for row in words:
            span = row["native"]["span"]
            weight = word_weights(edges, span["start_s"], span["end_s"])
            distance = weight @ progress
            if distance <= 0 or not np.any(weight * terminal.cpu().numpy()):
                continue
            weights.append(weight / distance)
            desired.append(expm1(-mean(row["signed_target_log_ratio"].values())))
        matrix = torch.tensor(np.asarray(weights), device="cuda", dtype=torch.float32)
        if not desired or not torch.isfinite(matrix).all():
            raise ValueError(f"No usable signed timing targets for {captured['id']} / {pace}")
        result[pace] = hidden, logits, base, terminal, matrix, matrix.new_tensor(desired)
    return result


def terms(example, condition):
    hidden, logits, base, terminal, matrix, target = example
    controlled = tilt_logits(hidden, logits, condition, scale=terminal)
    update = expected_advance(controlled) - base
    response = matrix @ update
    word_loss = F.smooth_l1_loss(response, target, beta=.15)
    drift = F.kl_div(controlled.log_softmax(-1), logits.log_softmax(-1), reduction="batchmean", log_target=True)
    unsupported = matrix.abs().sum(0) == 0
    gap_loss = (update.square() * unsupported).mean()
    return word_loss, drift, gap_loss


def optimize(examples, blank, mode, iterations):
    weights = torch.nn.Parameter(blank.clone() if mode == "context" else blank[-1:].clone())
    optimizer = torch.optim.AdamW([weights], lr=.025)
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        condition = weights if mode == "context" else F.pad(weights, (len(blank) - 1, 0))
        losses = []
        for sample in examples:
            words, drift, gaps = terms(sample, condition)
            losses.append(words + .4 * drift + .35 * gaps)
        loss = torch.stack(losses).mean() + .01 * weights.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weights], 1., error_if_nonfinite=True)
        optimizer.step()
    return (weights if mode == "context" else F.pad(weights, (len(blank) - 1, 0))).detach()


@torch.no_grad()
def check(example, condition):
    return [float(value) for value in terms(example, condition)]


def fit(args):
    targets = read_pinned(args.source, args.source_sha256)
    capture = read_pinned(args.native / "capture/summary.json", targets["native_capture_sha256"])
    source = read_pinned(args.native / "capture/source.json", args.capture_source_sha256)
    audit, spec = approved_model(args)
    if source["voice_sha256"] != audit["conditioning"]["sha256"] or source["audit_sha256"] != args.audit_sha256:
        raise ValueError("The native training traces use a different original Talker")
    cases = {row["id"]: row for row in capture["rows"]}
    groups = defaultdict(lambda: defaultdict(list))
    for row in targets["rows"]:
        identifier = row["native"]["id"]
        case = cases[identifier]
        if (row["text_sha256"] != transcript_digest(case["tagged_text"])
                or any(row["native"][key] != case[key] for key in ("waveform_sha256", "latent_sha256"))):
            raise ValueError("Signed targets must use native training frames from the registered text")
        groups[identifier][row["pace"]].append(row)
    if set(cases) != set(groups) or any(set(pair) != set(PACE) for pair in groups.values()):
        raise ValueError("Require both signed directions for every fitting script")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    model, _ = spec.load(str(args.model), "cuda")
    model.eval().requires_grad_(False)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    encoded = {}
    for index, (key, capture_row) in enumerate(cases.items(), 1):
        encoded[key] = encode(args.native / "capture" / f"{key}.safetensors", capture_row, groups[key], model, spec)
        print(f"encode {index}/{len(cases)} {key}", flush=True)
    sample = next(iter(encoded.values()))[PACE[0]]
    blank = sample[0].new_zeros(sample[0].shape[-1] + 1)
    all_weights, fits = {}, {}
    total = len(encoded) * len(PACE) * 2 + len(PACE)
    progress = 0
    for pace in PACE:
        folds = []
        for held, original in encoded.items():
            train = [row[pace] for key, row in encoded.items() if key != held]
            result = {"script": held, "stock": check(original[pace], blank)}
            for mode in ("offset", "context"):
                fitted = optimize(train, blank, mode, args.iterations)
                result[mode] = check(original[pace], fitted)
                progress += 1
                print(f"fit {progress}/{total} {pace} {mode} {held}", flush=True)
            folds.append(result)
        averages = {key: mean(fold[key][0] for fold in folds) for key in ("stock", "offset", "context")}
        selected = min(("offset", "context"), key=averages.__getitem__)
        weights = optimize([row[pace] for row in encoded.values()], blank, selected, args.iterations)
        all_weights[pace] = weights.cpu().contiguous()
        fits[pace] = {"selected": selected, "script_holdout_word_loss": averages, "folds": folds,
                      "usable_word_targets": sum(len(row[pace][-1]) for row in encoded.values())}
        progress += 1
        print(f"fit {progress}/{total} {pace} final", flush=True)
    path = args.out / "advance.safetensors"
    save_file(all_weights, path)
    write_json(args.out / "summary.json", {"scope": "Native word progress fit, evaluated on captured states during optimizer selection.",
               "source_sha256": args.source_sha256, "capture_source_sha256": args.capture_source_sha256,
               "audit_sha256": args.audit_sha256, "voice_sha256": audit["conditioning"]["sha256"],
               "lookahead": spec.LA, "weights_sha256": digest(path), "fits": fits,
               "fitting_text_sha256": sorted(transcript_digest(row["tagged_text"]) for row in cases.values()),
               "peak_mib": torch.cuda.max_memory_reserved() / 1024**2})


def render(args):
    audit, spec = approved_model(args)
    model = read_pinned(args.fit, args.fit_sha256)
    cases = read_pinned(args.panel, args.panel_sha256)
    path = args.fit.with_name("advance.safetensors")
    if (digest(path) != model["weights_sha256"] or spec.LA != model["lookahead"]
            or model["voice_sha256"] != audit["conditioning"]["sha256"] or model["audit_sha256"] != args.audit_sha256
            or set(model["fitting_text_sha256"]) & {transcript_digest(row["text"]) for row in cases}):
        raise ValueError("Fresh evaluation requires frozen controls and source-disjoint prompts")
    fitted = load_file(path)
    if set(fitted) != set(PACE):
        raise ValueError("Expected the two signed native advance controls")
    controls, panel, seeds = {}, [], {}
    for index, row in enumerate(cases):
        zero = torch.zeros_like(fitted[PACE[0]])
        arms = [("stock", None)] if args.arm == "stock" else [("zero", zero)] + [
            (f"{pace}-{int(level * 100)}", fitted[pace] * level) for pace in PACE for level in LEVELS]
        for arm, weight in arms:
            identifier = f"{row['id']}-{arm}"
            controls[identifier] = weight
            panel.append((identifier, "en", row["text"]))
            seeds[identifier] = SEED + index
    candidate = None if args.arm == "stock" else controls
    conditions = {name: None for name in seeds}
    identity = {"audit_sha256": args.audit_sha256, "voice_sha256": model["voice_sha256"],
                "panel_sha256": args.panel_sha256, "fit_sha256": args.fit_sha256,
                "advance_controls_sha256": controls_digest(controls) if candidate is not None else None,
                "delivery_panel_sha256": delivery_panel_digest(conditions, seeds)}
    result = capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
                             seed=SEED, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
                             max_audio_hours=.35, advance_controls=candidate, track_cursors=True, track_advance=True,
                             independent_render_phase=True, advance_lookahead=spec.LA if candidate is not None else None,
                             restore_advance_phase=candidate is not None, case_seeds=seeds,
                             delivery_conditions=conditions)
    if result["replay_exact"] != len(panel) or result["completed"] != len(panel):
        raise ValueError("Each fresh native utterance must replay exactly")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    subtools = parser.add_subparsers(required=True)
    training = subtools.add_parser("fit")
    evaluation = subtools.add_parser("render")
    for command in (training, evaluation):
        for key in ("audit", "model", "upstream", "out"):
            command.add_argument(f"--{key}", type=Path, required=True)
        command.add_argument("--audit-sha256", required=True)
        command.add_argument("--gpu", required=True)
        command.add_argument("--memory-mib", required=True, type=int)
    for key in ("native", "source"):
        training.add_argument(f"--{key}", type=Path, required=True)
    training.add_argument("--source-sha256", required=True)
    training.add_argument("--capture-source-sha256", required=True)
    training.add_argument("--iterations", type=int, default=48)
    training.set_defaults(handler=fit)
    for key in ("fit", "panel"):
        evaluation.add_argument(f"--{key}", type=Path, required=True)
        evaluation.add_argument(f"--{key}-sha256", required=True)
    evaluation.add_argument("--arm", choices=("stock", "controlled"), required=True)
    evaluation.set_defaults(handler=render)
    opts = parser.parse_args()
    opts.handler(opts)
