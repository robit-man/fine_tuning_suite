"""Evaluate a lexical rehearsal checkpoint on fresh script-held native speech."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    selection = read_pinned(args.selection, args.selection_sha256)
    fit_path = args.selection.parent / selection["fit_path"]
    fit = read_pinned(fit_path, selection["fit_sha256"])
    if fit["plan_sha256"] != args.plan_sha256 or fit["parent_fit_sha256"] != plan["fit_sha256"]:
        raise ValueError("The held evaluation uses a different rehearsal checkpoint")
    parent = args.parent
    registered = read_pinned(parent / "registration.json", plan["registration_sha256"])
    stock = read_pinned(parent / "capture/source.json", plan["stock_source_sha256"])
    reference = read_pinned(parent / "held/summary.json", selection["previous_held_sha256"])
    old_stock = {row["id"]: row for row in reference["rows"]}
    base_fit = read_pinned(parent / "fit-3/summary.json", plan["fit_sha256"])
    audit = read_pinned(args.audit, stock["audit_sha256"])
    if (stock["upstream_commit"] != audit["source_revision"]
            or stock["voice_sha256"] != audit["conditioning"]["sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Changed original Talker, voice or model sources")
    verify_speech_assets(args.model, audit)
    inherited = parent / "fit-3/conditions.safetensors"
    candidate = fit_path.parent / "conditions.safetensors"
    if digest(inherited) != base_fit["checkpoint_sha256"] or digest(candidate) != fit["conditions_sha256"]:
        raise ValueError("Changed original delivery or lexical rehearsal weights")
    base_weights = load_file(inherited)["global_condition"]
    vectors = load_file(candidate)["global_condition"]
    if (fit["grades"] != ["low", "medium", "high"] or vectors.shape != (len(fit["styles"]), 3, base_weights.shape[-1])
            or not torch.isfinite(vectors).all()):
        raise ValueError("Three registered finite strengths are required")
    held = [row["id"] for row in registered["rows"] if row["split"] == "dev"]
    if held != plan["cases"]["dev"] or sorted(held) != sorted(fit["protected_held_scripts"]):
        raise ValueError("The optimizer did not protect this held script cohort")
    if stock["weight_storage"] != "host_embeddings_native_graph_precision":
        raise ValueError("Expected the pinned compact Talker runtime")
    checkout = (args.upstream / "sophon_expressive").resolve()
    sys.path.insert(0, str(checkout))
    model_module = importlib.import_module("talker220_model")
    if Path(model_module.__file__).resolve() != checkout / "talker220_model.py":
        raise ValueError("Compact inference requires the audited Talker checkout")
    use_host_embeddings(model_module)
    keep_graph_weights_in_native_precision(model_module, decoder=True)
    panel, controls, seeds = [], {}, {}
    for index, case in enumerate(registered["rows"]):
        if case["id"] not in held:
            continue
        direction = case["style"]
        old_light, old_strong = base_weights[base_fit["styles"].index(direction)].float()
        low, medium, high = vectors[fit["styles"].index(direction)].float()
        arms = (("stock", None), ("prior-light", old_light), ("prior-strong", old_strong),
                ("low", low), ("medium", medium), ("high", high))
        for arm, condition in arms:
            identifier = f"{case['id']}-{arm}"
            panel.append((identifier, "en", case["text"]))
            controls[identifier] = condition
            seeds[identifier] = stock["seed"] + index
    identity = {
        "audit_sha256": stock["audit_sha256"], "voice_sha256": stock["voice_sha256"],
        "upstream_commit": stock["upstream_commit"], "weight_storage": stock["weight_storage"], "model": stock["model"],
        "panel_sha256": sha256(json.dumps(panel, ensure_ascii=False).encode()).hexdigest(),
        "response_plan_sha256": args.plan_sha256, "response_split": "dev",
        "lexical_fit_sha256": selection["fit_sha256"], "overlay_sha256": fit["conditions_sha256"],
        "selection_sha256": args.selection_sha256, "delivery_panel_sha256": delivery_panel_digest(controls, seeds),
    }
    punctuation_fit = None
    if args.punctuation_fit is not None:
        punctuation_fit = read_pinned(args.punctuation_fit, args.punctuation_fit_sha256)
        if (punctuation_fit["voice_sha256"] != stock["voice_sha256"]
                or punctuation_fit["native_source_revision"] != stock["upstream_commit"]):
            raise ValueError("The punctuation component uses a different native voice or Talker")
        identity["punctuation_fit_sha256"] = args.punctuation_fit_sha256
    result = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel, seed=stock["seed"],
        lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity, max_audio_hours=1.,
        track_cursors=True, independent_render_phase=True, delivery_conditions=controls, case_seeds=seeds,
        track_advance=punctuation_fit is not None, punctuation_fit=punctuation_fit,
        resume=args.resume,
    )
    if result["completed"] != len(panel) or result["replay_exact"] != len(panel):
        raise ValueError("The held native renders must complete and replay byte for byte")
    arms = {"stock": "stock", "prior-light": "light", "prior-strong": "strong"}
    controls_exact = []
    for row in result["rows"]:
        prefix, number, arm = row["id"].split("-", 2)
        if arm in arms:
            prior = f"{prefix}-{number}-{arms[arm]}"
            controls_exact.append({"id": row["id"], "previous": prior,
                                   "pcm_exact": row["waveform_sha256"] == old_stock[prior]["waveform_sha256"]})
    write_json(args.out / "control-identity.json", {"capture_sha256": digest(args.out / "summary.json"),
                                                   "previous_held_sha256": selection["previous_held_sha256"],
                                                   "controls": controls_exact})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "plan", "selection", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("dev",), required=True)
    for name in ("plan-sha256", "selection-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--punctuation-fit", type=Path)
    parser.add_argument("--punctuation-fit-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if bool(args.punctuation_fit) != bool(args.punctuation_fit_sha256):
        parser.error("Supply the punctuation component and its pinned SHA-256 together")
    run(args)
