"""Fit graded affect timing through the original Talker advance distribution."""

from argparse import ArgumentParser
from collections import defaultdict
from math import sqrt
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_native_training_clock import fractional_clock
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import decode
from fit_signed_native_advance import approved_model, word_weights
from prepare_talker_codec_alignment import emitted_codes
from training_suite.training.sophon_voice.advance import expected_advance, terminal_advance_scale, tilt_logits
from training_suite.training.sophon_voice.data import transcript_digest


GRADES = ("light", "strong")
RIDGE = {"offset": (.08,), "context": (.25, .08)}
TRANSPORT_GAINS = (.0625, .125, .25, .5, 1.)


def spans(native):
    ctc = native["ctc"]
    return ((ctc["start_s"], ctc["end_s"]), native["whisper"])


def targets(args, identity):
    from fit_graded_residual_gain import fitting_inputs
    from score_graded_native_delivery import provider_targets

    parent = read_pinned(args.registration, args.registration_sha256)
    examples, original = fitting_inputs(args, parent)
    if any(original[key] != identity[key] for key in ("voice_sha256", "audit_sha256")):
        raise ValueError("Use the original Talker and speaker across the graded training sources")
    by_case = defaultdict(list)
    fitting_scripts = set()
    for root, case, take, _, words in examples:
        script = transcript_digest(take["tagged_text"])
        fitting_scripts.add(script)
        provider = provider_targets(case)
        for word in words:
            for grade, duration in zip(GRADES, provider[word["index"]][2:].T, strict=True):
                by_case[(root, take["id"])].append((case["style"], grade, word["native"], duration, "triplet"))

    extra = read_pinned(args.strong_timing, args.strong_timing_sha256)
    if (extra["clocks"] != ["ctc", "whisper"]
            or extra["active_fit_sha256"] != args.recovery_fit_sha256
            or extra["benchmark_sha256"] != args.benchmark_sha256):
        raise ValueError("The added word timings must come from the verified disjoint strong endpoint split")
    root = args.provider / "native-training-anchors"
    mel = read_pinned(root / "mels/summary.json", extra["mels_sha256"])
    original = read_pinned(root / "capture/source.json", mel["capture_source_sha256"])
    archived = read_pinned(root / "capture/summary.json", mel["capture_summary_sha256"])
    if any(original[key] != identity[key] for key in ("voice_sha256", "audit_sha256")):
        raise ValueError("The additional word timings came from a different source voice")
    cases = {row["id"]: row for row in archived["rows"]}
    shared = defaultdict(list)
    for row in extra["rows"]:
        take = cases[row["native_id"]]
        if (take["tagged_text"] != row["text"] or transcript_digest(row["text"]) in fitting_scripts
                or take["latent_sha256"] != row["native_latent_sha256"] or take["waveform_sha256"] != row["native_sha256"]):
            raise ValueError("A recovered training endpoint overlaps an earlier script or has different audio")
        for word in row["targets"]:
            shared[(row["native_id"], row["style"], word["index"])].append(word)
    for (identifier, style, _), words in shared.items():
        native = words[0]["native"]
        if any(row["native"] != native for row in words):
            raise ValueError("Recovered strong endpoints must share the same original word anchors")
        duration = np.median([word["duration_change_ms"] for word in words], axis=0)
        by_case[(root, identifier)].append((style, "strong", native, duration, "recovered"))

    captures = {(root, take["id"]): take for root, _, take, _, _ in examples}
    captures.update({(root, identifier): take for identifier, take in cases.items() if (root, identifier) in by_case})
    return parent, by_case, captures


@torch.no_grad()
def encode(root, captured, records, model, spec, *, token_timing=False):
    path = root / "capture" / f"{captured['id']}.safetensors"
    if not captured["native_replay_exact"] or digest(path) != captured["latent_sha256"]:
        raise ValueError("Use byte-exact native Talker frames with their archived cursor trace")
    packet = load_file(path, device="cuda")
    frames, memory = packet["frames"], packet["text_memory"]
    clock = captured["text_alignment"]
    cursors = clock["pre_step_cursors"]
    output, cursor = decode(model, spec, frames, memory, clock, cursors, packet.get("text_condition"))
    hidden, logits = output.hidden[0, :-1].float(), output.advance_logits[0, :-1].float()
    scale = terminal_advance_scale(cursor[:-1], len(clock["token_ids"]), spec.LA)
    steps = torch.arange(logits.shape[-1], dtype=torch.float32, device=logits.device)
    expected = expected_advance(logits)
    edges = np.asarray([.04 * emitted_codes(frame) for frame in range(len(frames) + 1)])
    progress = fractional_clock(captured)
    if token_timing:
        from fit_native_token_timing import make_examples

        return make_examples(captured, records, edges, progress, (hidden, logits, scale, expected))
    variance = ((logits.softmax(-1) @ steps.square()) - expected.square()).clamp_min(0.)
    features = torch.cat((hidden / sqrt(hidden.shape[-1]), torch.ones_like(scale[:, None])), dim=1)
    derivative = features * (scale * variance)[:, None]
    progress = np.diff(progress)
    script = transcript_digest(captured["tagged_text"])
    observations = defaultdict(list)
    terminal = scale.cpu().numpy()
    for style, grade, native, durations, source in records:
        for (start, stop), change in zip(spans(native), durations, strict=True):
            weight = word_weights(edges, start, stop)
            voice_progress = weight @ progress
            if stop <= start or voice_progress <= .05 or not np.any(weight * terminal):
                continue
            clock_ratio = np.clip(1. + (change / 1000.) / (stop - start), .67, 1.5)
            matrix = torch.as_tensor(weight / voice_progress, device=logits.device, dtype=logits.dtype)
            observations[(style, grade)].append((script, source, matrix, float(1. / clock_ratio - 1.)))
    encoded = {}
    for key, rows in observations.items():
        matrix = torch.stack([row[2] for row in rows])
        encoded[key] = {
            "script": script, "cases": len(rows), "recovered": sum(row[1] == "recovered" for row in rows),
            "target": matrix.new_tensor([row[3] for row in rows]),
            "features": matrix @ derivative, "matrix": matrix, "head": (hidden, logits, scale, expected),
        }
    return encoded


def ridge(rows, mode):
    """Solve in the observation space when the native hidden state is wider."""
    count = len(rows)
    target = torch.cat([row["target"] / sqrt(row["cases"] * count) for row in rows])
    full = torch.cat([row["features"] / sqrt(row["cases"] * count) for row in rows])
    if mode == "offset":
        column = full[:, -1]
        estimate = (column @ target) / (column.square().sum() + RIDGE[mode][0])
        return torch.nn.functional.pad(estimate[None], (full.shape[-1] - 1, 0))
    regularizer = full.new_full((full.shape[-1],), RIDGE[mode][0])
    regularizer[-1] = RIDGE[mode][1]
    design = full / regularizer.sqrt()
    gram = design @ design.T + torch.eye(design.shape[0], device=design.device, dtype=design.dtype)
    return (design.T @ torch.linalg.solve(gram, target)) / regularizer.sqrt()


@torch.no_grad()
def error(row, condition):
    hidden, logits, scale, stock = row["head"]
    predicted = expected_advance(tilt_logits(hidden, logits, condition, scale=scale))
    delta = row["matrix"] @ (predicted - stock)
    return float((delta - row["target"]).abs().mean())


def fit(args):
    if args.transport_gain_grid and not args.token_timing:
        raise ValueError("The transport gain grid requires token timing supervision")
    audit, spec = approved_model(args)
    identity = {"voice_sha256": audit["conditioning"]["sha256"], "audit_sha256": args.audit_sha256}
    parent, registered, captures = targets(args, identity)
    torch.set_num_threads(2)
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(fraction)
    model, _ = spec.load(str(args.model), "cuda")
    model.eval().requires_grad_(False)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "recordings": len(registered)})
    by_condition = defaultdict(list)
    for index, (key, records) in enumerate(registered.items(), 1):
        for condition, value in encode(key[0], captures[key], records, model, spec,
                                       token_timing=args.token_timing).items():
            by_condition[condition].append(value)
        print(f"encode {index}/{len(registered)} {key[1]}", flush=True)

    blank = model.bos.new_zeros(model.bos.numel() + 1, dtype=torch.float32)
    score = error
    if args.token_timing:
        from fit_native_token_timing import optimize, transition_error

        score = transition_error

    def learn(rows, mode):
        if args.token_timing:
            return optimize(rows, blank, mode, iterations=18)
        return ridge(rows, mode)

    gains = TRANSPORT_GAINS if args.transport_gain_grid else (1.,)
    variants = {mode if gain == 1. else f"{mode}@{gain:g}": (mode, gain) for mode in RIDGE for gain in gains}
    count_name = "agreed_frames" if args.token_timing else "word_clocks"
    coefficients, diagnostics = defaultdict(dict), {}
    for style in parent["styles"]:
        diagnostics[style] = {}
        for grade in GRADES:
            rows = by_condition[(style, grade)]
            scripts = {row["script"] for row in rows}
            folds = []
            for script in sorted(scripts) if len(scripts) > 1 else ():
                train = [row for row in rows if row["script"] != script]
                hold = [row for row in rows if row["script"] == script]
                learned = {mode: learn(train, mode) for mode in RIDGE}
                selected = {"stock": blank, **{name: learned[mode] * gain for name, (mode, gain) in variants.items()}}
                errors = {mode: float(np.mean([score(row, coefficients) for row in hold]))
                          for mode, coefficients in selected.items()}
                folds.append({"script": script, count_name: sum(row["cases"] for row in hold), **errors})
            averages = {name: float(np.mean([row[name] for row in folds]))
                        for name in ("stock", *variants)} if folds else {}
            chosen = min(averages, key=averages.get) if averages else "stock"
            mode, gain = variants.get(chosen, ("stock", 0.))
            result = learn(rows, mode) * gain if gain else blank
            coefficients[style][grade] = result.cpu().contiguous()
            diagnostics[style][grade] = {"selected": chosen, "folds": folds, "mean_error": averages,
                                         count_name: sum(row["cases"] for row in rows),
                                         "recovered_word_clocks": sum(row["recovered"] for row in rows)}
            if args.token_timing:
                diagnostics[style][grade]["requested_transitions"] = sum(
                    int((row["agreed"] & row["requested_move"]).sum()) for row in rows)
        print(f"fit {len(diagnostics)}/{len(parent['styles'])} {style}", flush=True)
    path = args.out / "advance.safetensors"
    save_file({style: torch.stack([values[grade] for grade in GRADES]) for style, values in coefficients.items()}, path)
    write_json(args.out / "summary.json", {
        **identity, "scope": "Native advance fit from paired word timings on archived training frames",
        "registration_sha256": args.registration_sha256, "strong_timing_sha256": args.strong_timing_sha256,
        "original_registration_sha256": parent["registration_sha256"],
        "additional_registration_sha256": parent["additional_registration_sha256"],
        "lookahead": spec.LA, "weights_sha256": digest(path), "styles": list(coefficients), "diagnostics": diagnostics,
        "advance_mode": "transport" if args.token_timing else "tilt",
        "selection_metric": "token_cursor_absolute_error" if args.token_timing else "word_progress_ratio_error",
        "candidate_gains": list(gains),
        "fitting_text_sha256": sorted({transcript_digest(take["tagged_text"]) for take in captures.values()}),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("original", "supplement", "provider", "registration", "strong-timing", "audit", "model", "upstream", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("registration", "strong-timing", "recovery-fit", "benchmark", "audit"):
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--token-timing", action="store_true")
    cli.add_argument("--transport-gain-grid", action="store_true")
    fit(cli.parse_args())
