"""Learn cadence by tilting the original Talker's token-advance distribution."""

from argparse import ArgumentParser
from collections import Counter
import importlib
import os
from pathlib import Path
from random import Random
import sys

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import decode, load_example, read_targets
from training_suite.training.sophon_voice.advance import MAX_TILT, terminal_advance_scale, tilt_logits
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def cursor_objective(hidden, logits, expected, scale, coefficient):
    controlled = tilt_logits(hidden, logits, coefficient, scale=scale).log_softmax(-1)
    original = logits.log_softmax(-1)
    increments = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    progress = (controlled.exp() @ increments).cumsum(0).clamp(max=expected[-1])
    position = F.relu(expected - progress) + F.relu(progress - expected - 1)
    # Each word transition matters even when an earlier error cancels a later one.
    span = 4
    observed_step = progress[span:] - progress[:-span]
    expected_step = expected[span:] - expected[:-span]
    local = (observed_step - expected_step).abs().sub(1).clamp_min(0).mean()
    retention = F.kl_div(controlled, original, reduction="batchmean", log_target=True)
    return position.mean(), local, retention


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

    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    styles = sorted({link["style"] for link in links.values()})
    indices = {style: index for index, style in enumerate(styles)}
    weights = Counter(links[key]["style"] for key in groups["train"])
    encoded = {}
    with torch.no_grad():
        for done, (key, row) in enumerate(rows.items(), 1):
            frames, memory, _, clock = load_example(row, args.targets.parent)
            output, cursor = decode(model, spec, frames.cuda(), memory.cuda(), clock,
                                    clock["training_target_cursors"], None)
            expected = cursor[1:].float()
            if len(expected) <= 4 or (expected[1:] < expected[:-1]).any():
                raise ValueError(f"Nonmonotone or incomplete speech cursor in {key}")
            scale = (terminal_advance_scale(cursor[:-1], len(clock["token_ids"]), terminal_lookahead)
                     if terminal_lookahead is not None else 1.)
            encoded[key] = (output.hidden[0, :-1].float(), output.advance_logits[0, :-1], expected, scale)
            print(f"encode {done}/{len(rows)} {key}", flush=True)
    dim = next(iter(encoded.values()))[0].shape[-1] + 1

    def score(parameters, keys, strength=1.):
        with torch.no_grad():
            evidence = torch.stack([torch.stack(cursor_objective(*encoded[key], parameters[indices[links[key]["style"]]] * strength))
                                    for key in keys]).mean(0).tolist()
        return dict(zip(("cursor_error_tokens", "local_error_tokens", "advance_kl"), evidence, strict=True))

    train, validation = groups["train"], groups["validation"]
    count = len(train) * args.epochs
    coefficients = torch.nn.Parameter(torch.zeros((len(styles), dim), device="cuda"))
    optimizer = torch.optim.AdamW([coefficients], lr=.010)
    stock = score(coefficients, validation)
    print(f"baseline validation {stock}", flush=True)
    history, best, ranked = [], None, float("inf")
    for epoch in range(args.epochs):
        keys = Random(20261211 + epoch).sample(train, len(train))
        for start in range(0, len(keys), 12):
            minibatch = keys[start:start + 12]
            optimizer.zero_grad(set_to_none=True)
            terms = []
            for key in minibatch:
                style = links[key]["style"]
                position, local, retention = cursor_objective(*encoded[key], coefficients[indices[style]])
                terms.append((position + .5 * local + 2. * retention) * (len(train) / (len(styles) * weights[style])))
            loss = torch.stack(terms).mean() + .002 * coefficients.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([coefficients], 1., error_if_nonfinite=True)
            optimizer.step()
            done = epoch * len(train) + start + len(minibatch)
            print(f"update {done}/{count} loss={loss.item():.6f}", flush=True)
        measured = score(coefficients, validation)
        history.append({"epoch": epoch + 1, **measured})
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
        "scope": "Native advance-only cadence fit on aligned teacher states.",
        "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
        "targets_sha256": args.targets_sha256, "audit_sha256": args.audit_sha256, "voice_sha256": audit["conditioning"]["sha256"],
        "train_cases": len(train), "validation_cases": len(validation), "styles": styles,
        "max_tilt": MAX_TILT, "terminal_lookahead": terminal_lookahead,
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
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    fit(cli.parse_args())
