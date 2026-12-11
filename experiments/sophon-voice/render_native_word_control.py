"""Render a frozen word-level control through the original tagged Talker route."""

from argparse import ArgumentParser
import importlib
import math
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from causal_native_drain import fence_terminal_drains
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def register(args):
    targets = read_pinned(args.targets, args.targets_sha256)
    corpus = read_pinned(args.corpus, args.corpus_sha256)
    fit = read_pinned(args.clocks, args.clocks_sha256)
    source = {row["id"]: row for row in corpus["samples"]}
    fit_actors = {row["actor"] for row in fit["rows"]}
    fit_scripts = {row["script_sha256"] for row in fit["rows"]}
    panel, pairs = [], []
    for row in (item for item in targets["rows"] if item["split"] == "dev"):
        if row["speaker_id"] in fit_actors or row["text_sha256"] in fit_scripts:
            raise ValueError("native word-control development must keep actors and scripts disjoint")
        raw = source[row["directed"]]["text_verbatim"]
        begin, end = row["emphasis_span"]
        if not 0 <= begin < end <= len(raw) or "<" in raw or "[" in raw:
            raise ValueError("ambiguous recorded emphasis span")
        tagged = raw[:begin] + "<strong>" + raw[begin:end] + "</strong>" + raw[end:]
        pair = f"word-dev-{len(pairs) + 1:03}"
        panel += [[f"{pair}-plain", "en", raw], [f"{pair}-marked", "en", tagged]]
        pairs.append({**row, "case": pair})
    if len(pairs) != sum(row["split"] == "dev" for row in targets["rows"]) or not pairs:
        raise ValueError("no complete held-out word-control cases")
    write_json(args.out / "panel.json", panel)
    write_json(args.out / "evaluation.json", {"targets_sha256": args.targets_sha256,
                                             "training_clock_sha256": args.clocks_sha256,
                                             "panel_sha256": digest(args.out / "panel.json"),
                                             "levels": [0.0, 0.5, 1.0, 1.5], "pairs": pairs})


def marked_memory(memory, count, offset, events, residual, span_channel):
    if events is None:
        return memory
    marked = (events[:, span_channel] > 0).nonzero().flatten()
    if not len(marked) or not torch.count_nonzero(residual):
        return memory
    if len(events) != count or offset + count != len(memory):
        raise ValueError("marked positions differ from the compiled native memory size")
    adjusted = memory.clone()
    positions = marked.to(memory.device) + offset
    adjusted[positions] = (memory[positions].float() + residual.to(memory.device)).to(memory.dtype)
    return adjusted


def scale_marked_residual(weights, axes, width, strength, *, energy=None, pitch=None):
    if axes == ["strength"] and weights.shape == (width,) and energy is None and pitch is None:
        return weights * strength
    if axes != ["relative_energy", "pitch"] or weights.shape != (2, width):
        raise ValueError("the checkpoint does not support the requested word-control axes")
    scales = (energy if energy is not None else strength, pitch if pitch is not None else strength)
    return weights.new_tensor(scales) @ weights


def render(args):
    from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel

    audit = read_pinned(args.audit, args.audit_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    registration = read_pinned(args.evaluation, args.evaluation_sha256)
    if (fit["audit_sha256"] != args.audit_sha256 or fit["clocks_sha256"] != registration["training_clock_sha256"]
            or not fit["best"] or not math.isfinite(args.strength) or args.strength not in registration["levels"]):
        raise ValueError("capture requires the admitted word-control fit and a registered strength")
    if fit.get("control_layer", "text_memory") != "text_memory":
        raise ValueError("decoder-conditioning fits require an independently verified streaming word clock")
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("word-control capture requires the audited original Talker")
    verify_speech_assets(args.model, audit)
    checkpoint = args.fit.parent / "word-control.safetensors"
    if digest(checkpoint) != fit["best"]["checkpoint_sha256"]:
        raise ValueError("the selected word-control weights changed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("word-control capture exceeded its declared GPU lease")
    explicit = (args.relative_energy_strength, args.pitch_strength)
    if any(value is not None and (not math.isfinite(value) or not 0 <= value <= max(registration["levels"]))
           for value in explicit):
        raise ValueError("independent strengths must be finite and within the registered range")
    axes = fit.get("control_axes", ["strength"])
    width = audit["representation"]["talker_hidden_width"]
    weights = load_file(checkpoint)["marked_text_residual"].float()
    residual = scale_marked_residual(weights, axes, width, args.strength, energy=explicit[0], pitch=explicit[1])
    if not torch.isfinite(residual).all():
        raise ValueError("unexpected native word-control tensor")
    panel = read_panel(args.evaluation.parent / "panel.json", registration["panel_sha256"])
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_EVTOK="1", E2V2_CFG="0", S220_NT="2",
                      S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    if args.causal_drain:
        fence_terminal_drains(engine)
    original_prep = engine.FG.prep
    span_channel = engine.S.EV_NC + engine.MK.SP["strong"]

    def prepare(model, tokenizer, texts, languages, conds=None):
        compiled = original_prep(model, tokenizer, texts, languages, conds)
        events = [(row or {}).get("evv") for row in conds] if conds else [None] * len(compiled)
        return [(marked_memory(memory, count, offset, ev, residual, span_channel), count, offset, condition)
                for (memory, count, offset, condition), ev in zip(compiled, events, strict=True)]

    engine.FG.prep = prepare
    identity = {"audit_sha256": args.audit_sha256, "panel_sha256": registration["panel_sha256"],
                "model": audit["model"], "upstream_commit": audit["source_revision"],
                "voice_sha256": audit["conditioning"]["sha256"], "word_control_strength": args.strength,
                "word_control_fit_sha256": args.fit_sha256, "word_control_sha256": digest(checkpoint), "word_control_axes": axes,
                "word_control_renderer_sha256": digest(Path(__file__)), "causal_drain": args.causal_drain}
    if any(value is not None for value in explicit):
        identity["word_control_explicit_strengths"] = dict(zip(axes, explicit, strict=True))
    result = capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel, seed=args.seed,
                             lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity, max_audio_hours=.25,
                             resume=args.resume, track_cursors=True, track_text_memory=True)
    if result["replay_exact"] != len(panel) or result["completed"] != len(panel):
        raise RuntimeError("native word-control render or its replay was incomplete")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    plan_cli = commands.add_parser("register")
    plan_cli.set_defaults(run=register)
    for name in ("targets", "corpus", "clocks"):
        plan_cli.add_argument(f"--{name}", required=True, type=Path)
        plan_cli.add_argument(f"--{name}-sha256", required=True)
    capture = commands.add_parser("render")
    capture.set_defaults(run=render)
    for name in ("audit", "fit", "evaluation"):
        capture.add_argument(f"--{name}", required=True, type=Path)
        capture.add_argument(f"--{name}-sha256", required=True)
    for name in ("upstream", "model"):
        capture.add_argument(f"--{name}", required=True, type=Path)
    capture.add_argument("--strength", required=True, type=float)
    capture.add_argument("--relative-energy-strength", type=float)
    capture.add_argument("--pitch-strength", type=float)
    capture.add_argument("--gpu", required=True)
    capture.add_argument("--memory-mib", required=True, type=int)
    capture.add_argument("--seed", default=20261206, type=int)
    capture.add_argument("--resume", action="store_true")
    capture.add_argument("--causal-drain", action="store_true")
    for command in (plan_cli, capture):
        command.add_argument("--out", required=True, type=Path)
    options = cli.parse_args()
    options.run(options)
