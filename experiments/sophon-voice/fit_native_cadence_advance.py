"""Learn cadence by tilting the original Talker's token-advance distribution."""

from argparse import ArgumentParser
from collections import Counter
import importlib
from itertools import accumulate
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import decode, load_example, load_native_replay, read_targets
from prepare_talker_codec_alignment import emitted_codes
from probe_native_cadence import frame_targets, panel, segments
from training_suite.training.sophon_voice.advance import MAX_TILT, terminal_advance_scale, tilt_logits
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


LOCAL_WEIGHTS = (.5, 2., 8.)


def cursor_objective(hidden, logits, expected, scale, coefficient, *, native=None):
    controlled = tilt_logits(hidden, logits, coefficient, scale=scale).log_softmax(-1)
    original = logits.log_softmax(-1)
    steps = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    increments = controlled.exp() @ steps
    if native is None:
        progress = increments.cumsum(0).clamp(max=expected[-1])
        position = F.relu(expected - progress) + F.relu(progress - expected - 1)
    else:
        # Keep the observed cursor clock, including the original forced moves.
        # Only attribute the change in expected advance to the fitted head.
        progress = (native + (increments - original.exp() @ steps).cumsum(0)).clamp(0, native[-1])
        position = (progress - expected).abs()
    # Each word transition matters even when an earlier error cancels a later one.
    span = 4
    observed_step = progress[span:] - progress[:-span]
    expected_step = expected[span:] - expected[:-span]
    local = (observed_step - expected_step).abs()
    if native is None:
        local = local.sub(1).clamp_min(0)
    retention = F.kl_div(controlled, original, reduction="batchmean", log_target=True)
    return position.mean(), local.mean(), retention


def retimed_native_cursor(cursors, case):
    """Map the observed cursor against a style-directed word and pause clock."""
    code_frames = 2  # A 40 ms speech code occupies two 20 ms mel frames.
    clock = np.asarray([emitted_codes(step) * code_frames for step in range(len(cursors))])
    spans, _ = segments(case["anchors"], clock[-1])
    source_edges = [0, *(stop for _, stop, _ in spans)]
    target_edges = [0, *accumulate(frame_targets(spans, case["amounts"], 1.))]
    source_times = np.interp(clock[1:], target_edges, source_edges)
    return np.interp(source_times, clock, cursors)


def native_example(row, case, trace=None):
    pair = row["pair"]
    frames, cursors = load_native_replay(pair)
    clock = pair["text_alignment"]
    memory_path = Path(pair["compiled_text_file"])
    if digest(memory_path) != pair["compiled_text_sha256"]:
        raise ValueError("Native cadence compiled text changed")
    memory = load_file(memory_path)["text_memory"]
    if trace is None:
        target = retimed_native_cursor([*cursors, len(clock["token_ids"]) - 1], case)
        return frames, memory, clock, cursors, target, None
    if (trace["latent_sha256"] != pair["native_latent_sha256"]
            or any(trace["text_alignment"][field] != clock[field] for field in
                   ("token_ids", "register", "text_context_length", "pre_step_cursors"))):
        raise ValueError("Native fractional clock does not match the training case")
    native = fractional_clock(trace)
    return frames, memory, clock, cursors, retimed_native_cursor(native, case), native[1:]


def fit(args):
    rows, links, groups = read_targets(args)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Cadence advance requires the pinned native source")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Cadence advance requires the exact broker CUDA scope")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(20261211)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    spec = importlib.import_module("talker220_model")
    model, _ = spec.load(str(args.model), "cuda")
    model.eval().requires_grad_(False)
    terminal_lookahead = spec.LA if args.preserve_terminal else None
    native_cases = None
    if args.fit:
        native_cases = {key: value for cohort in ("train", "validation") for key, value in panel(args, cohort=cohort).items()}
        if native_cases.keys() != rows.keys():
            raise ValueError("Native cadence timing does not cover the exact optimizer split")
    trace_rows = None
    if args.fractional_clock:
        checked = read_pinned(args.fractional_clock, args.fractional_clock_sha256)
        if not checked["compatible"] or checked["voice_sha256"] != audit["conditioning"]["sha256"]:
            raise ValueError("Native cadence requires byte-matched fractional traces from the pinned voice")
        observed = read_pinned(Path(checked["trace_summary_file"]), checked["trace_summary_sha256"])
        trace_rows = {row["id"]: row for row in observed["rows"]}

    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    styles = sorted({link["style"] for link in links.values()})
    indices = {style: index for index, style in enumerate(styles)}
    encoded = {}
    with torch.no_grad():
        for done, (key, row) in enumerate(rows.items(), 1):
            fractional = None
            if native_cases is None:
                frames, memory, _, clock = load_example(row, args.targets.parent)
                cursors, target = clock["training_target_cursors"], None
            else:
                case = native_cases[key]
                trace = None if trace_rows is None else trace_rows[case["native"]]
                frames, memory, clock, cursors, target, fractional = native_example(row, case, trace)
            output, cursor = decode(model, spec, frames.cuda(), memory.cuda(), clock, cursors, None)
            observed = cursor[1:].float()
            if fractional is not None:
                observed = torch.as_tensor(fractional, device="cuda", dtype=torch.float32)
            expected = observed if target is None else torch.as_tensor(target, device="cuda", dtype=torch.float32)
            if len(expected) <= 4 or (expected[1:] < expected[:-1]).any():
                raise ValueError(f"Nonmonotone or incomplete speech cursor in {key}")
            scale = (terminal_advance_scale(cursor[:-1], len(clock["token_ids"]), terminal_lookahead)
                     if terminal_lookahead is not None else 1.)
            encoded[key] = (output.hidden[0, :-1].float(), output.advance_logits[0, :-1], expected, scale,
                            None if target is None else observed)
            print(f"encode {done}/{len(rows)} {key}", flush=True)
    dim = next(iter(encoded.values()))[0].shape[-1] + 1

    def objective(key, coefficient):
        hidden, logits, expected, scale, native = encoded[key]
        return cursor_objective(hidden, logits, expected, scale, coefficient, native=native)

    def score(parameters, keys, strength=1.):
        with torch.no_grad():
            evidence = torch.stack([torch.stack(objective(key, parameters[indices[links[key]["style"]]] * strength))
                                    for key in keys]).mean(0).tolist()
        return dict(zip(("cursor_error_tokens", "local_error_tokens", "advance_kl"), evidence, strict=True))

    train, validation = groups["train"], groups["validation"]
    folds = list(GroupKFold(n_splits=3).split(train, groups=[links[key]["text_sha256"] for key in train])) if args.tune_local_weight else []
    count = (len(train) + len(LOCAL_WEIGHTS) * sum(len(fold_train) for fold_train, _ in folds)) * args.epochs
    done = 0
    zero = torch.zeros((len(styles), dim), device="cuda")

    def optimize(training, local_weight):
        nonlocal done
        weights = Counter(links[key]["style"] for key in training)
        coefficients = torch.nn.Parameter(zero.clone())
        optimizer = torch.optim.AdamW([coefficients], lr=.010)
        for epoch in range(args.epochs):
            keys = Random(20261211 + epoch).sample(training, len(training))
            for start in range(0, len(keys), 12):
                minibatch = keys[start:start + 12]
                optimizer.zero_grad(set_to_none=True)
                terms = []
                for key in minibatch:
                    style = links[key]["style"]
                    position, local, retention = objective(key, coefficients[indices[style]])
                    terms.append((position + local_weight * local + 2. * retention)
                                 * (len(training) / (len(styles) * weights[style])))
                loss = torch.stack(terms).mean() + .002 * coefficients.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([coefficients], 1., error_if_nonfinite=True)
                optimizer.step()
                done += len(minibatch)
                print(f"update {done}/{count} loss={loss.item():.6f}", flush=True)
            yield coefficients

    local_weight, weight_screen = .5, []
    for weight in LOCAL_WEIGHTS if folds else ():
        evidence = []
        for fit_indices, check_indices in folds:
            fitting, checking = ([train[index] for index in indices] for indices in (fit_indices, check_indices))
            *_, coefficients = optimize(fitting, weight)
            observed, baseline = score(coefficients, checking), score(zero, checking)
            evidence.append({"cases": len(checking), "candidate": observed, "stock": baseline})
        deltas = {metric: sum((row["candidate"][metric] - row["stock"][metric]) * row["cases"] for row in evidence) / len(train)
                  for metric in ("cursor_error_tokens", "local_error_tokens")}
        weight_screen.append({"weight": weight, "deltas": deltas, "folds": evidence})
    if weight_screen:
        # Prefer the lowest whole error among weights with no added local error.
        local_weight = min(weight_screen, key=lambda row: (
            max(0., row["deltas"]["local_error_tokens"]), row["deltas"]["cursor_error_tokens"]))["weight"]
        print(f"training fold local loss weight {local_weight}", flush=True)

    stock = score(zero, validation)
    print(f"baseline validation {stock}", flush=True)
    history, best, ranked = [], None, float("inf")
    for epoch, coefficients in enumerate(optimize(train, local_weight), 1):
        measured = score(coefficients, validation)
        history.append({"epoch": epoch, **measured})
        value = measured["cursor_error_tokens"] + .5 * measured["local_error_tokens"]
        if (measured["cursor_error_tokens"] < stock["cursor_error_tokens"]
                and measured["local_error_tokens"] <= stock["local_error_tokens"] and value < ranked):
            ranked = value
            best = coefficients.detach().clone()

    selected = {}
    if best is not None:
        path = args.out / "advance.safetensors"
        save_file({style: best[index].cpu().contiguous() for index, style in enumerate(styles)}, str(path))
        selected = {"sha256": digest(path), "optimizer_validation": score(best, validation),
                    "strength_review": {str(level): score(best, validation, level) for level in (0., .5, 1., 1.5)}}
    write_json(args.out / "summary.json", {
        "scope": ("Native advance-only cadence fit on original autoregressive cursor states." if native_cases is not None
                  else "Native advance-only cadence fit on aligned teacher states."),
        "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
        "targets_sha256": args.targets_sha256, "audit_sha256": args.audit_sha256, "voice_sha256": audit["conditioning"]["sha256"],
        "train_cases": len(train), "validation_cases": len(validation), "styles": styles,
        "max_tilt": MAX_TILT, "terminal_lookahead": terminal_lookahead,
        "timing_fit_sha256": args.fit_sha256,
        "fractional_clock_sha256": args.fractional_clock_sha256,
        "local_weight": local_weight, "training_weight_screen": weight_screen,
        "stock": stock, "history": history, "selected": selected,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "upstream", "registration", "targets", "audit", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "targets", "audit"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--epochs", type=int, default=4, choices=range(1, 17))
    cli.add_argument("--preserve-terminal", action="store_true")
    cli.add_argument("--fit", type=Path, help="Frozen style timing fit for native-generated cursor targets")
    cli.add_argument("--fit-sha256")
    cli.add_argument("--anchors", type=Path)
    cli.add_argument("--fractional-clock", type=Path, help="Verified native trace compatibility receipt")
    cli.add_argument("--fractional-clock-sha256")
    cli.add_argument("--tune-local-weight", action="store_true", help="Select local loss weight with script-disjoint training folds")
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    args = cli.parse_args()
    supplied = (args.fit, args.fit_sha256, args.anchors)
    if any(supplied) and (not all(supplied) or not args.preserve_terminal):
        cli.error("Native-generated cursor targets require --fit, --fit-sha256, --anchors and --preserve-terminal")
    if args.tune_local_weight and not args.fit:
        cli.error("Local-weight selection requires native-generated cursor targets")
    if bool(args.fractional_clock) != bool(args.fractional_clock_sha256) or (args.fractional_clock and not args.fit):
        cli.error("The verified fractional clock, digest and native timing fit must be supplied together")
    fit(args)
