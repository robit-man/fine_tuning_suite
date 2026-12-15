"""Measure generated voice changes along fixed graded Talker directions."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    original = read_pinned(args.parent / "registration.json", plan["registration_sha256"])
    source = read_pinned(args.parent / "capture/source.json", plan["stock_source_sha256"])
    fit = read_pinned(args.parent / "fit-3/summary.json", plan["fit_sha256"])
    audit = read_pinned(args.audit, source["audit_sha256"])
    expected = [case for case in original["rows"] if case["split"] == args.split]
    if plan["cases"].get(args.split) != [case["id"] for case in expected]:
        raise ValueError("The response plan changed the registered optimizer or held scripts")
    if (fit["registration_sha256"] != plan["registration_sha256"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["upstream_commit"] != audit["source_revision"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("The checkpoint and original speech sources disagree")
    verify_speech_assets(args.model, audit)
    path = args.parent / "fit-3/conditions.safetensors"
    if digest(path) != fit["checkpoint_sha256"]:
        raise ValueError("Unexpected graded delivery checkpoint")
    vectors = load_file(path)["global_condition"]
    if vectors.shape != (len(fit["styles"]), 2, audit["representation"]["talker_hidden_width"]):
        raise ValueError("Unexpected native condition geometry")
    if source["weight_storage"] != "host_embeddings_native_graph_precision":
        raise ValueError("Expected the verified compact runtime")
    checkout = (args.upstream / "sophon_expressive").resolve()
    sys.path.insert(0, str(checkout))
    spec = importlib.import_module("talker220_model")
    if Path(spec.__file__).resolve() != checkout / "talker220_model.py":
        raise ValueError("Compact capture requires the audited Talker model source")
    use_host_embeddings(spec)
    keep_graph_weights_in_native_precision(spec, decoder=True)
    conditions, panel, seeds = {}, [], {}
    if args.split == "dev":
        if args.selection is None or args.selection_sha256 is None:
            raise ValueError("Held rendering requires the sealed training-only selection")
        selection = read_pinned(args.selection, args.selection_sha256)
        if selection["plan_sha256"] != args.plan_sha256 or selection["selected"] is None:
            raise ValueError("The training selection did not admit a held candidate")
        selected = selection["selected"]
        arms = {
            "stock": None,
            "prior-light": plan["arms"]["light-100"],
            "prior-strong": plan["arms"]["strong-100"],
            "low": plan["arms"][selected["low"]],
            "medium": plan["arms"][selected["medium"]],
            "high": plan["arms"][selected["high"]],
        }
    else:
        arms = plan["arms"]
    for index, case in enumerate(original["rows"]):
        if case["split"] != args.split:
            continue
        light, strong = vectors[fit["styles"].index(case["style"])].float()
        for key, setting in arms.items():
            identifier = f"{case['id']}-{key}"
            condition = None
            if setting is not None:
                blend, amplitude = setting["strong_fraction"], setting["amplitude"]
                if not 0. <= blend <= 1. or not 0. < amplitude <= 1.5:
                    raise ValueError("Response arms must stay inside the registered bounded space")
                condition = torch.lerp(light, strong, blend) * amplitude
            panel.append((identifier, "en", case["text"]))
            conditions[identifier] = condition
            seeds[identifier] = source["seed"] + index
    identity = dict(
        audit_sha256=source["audit_sha256"], voice_sha256=source["voice_sha256"],
        upstream_commit=source["upstream_commit"], model=source["model"],
        weight_storage=source["weight_storage"], fit_sha256=plan["fit_sha256"],
        panel_sha256=sha256(json.dumps(panel, ensure_ascii=False).encode()).hexdigest(),
        response_plan_sha256=args.plan_sha256, response_split=args.split, arms=list(arms),
        overlay_sha256=fit["checkpoint_sha256"], selection_sha256=args.selection_sha256,
        delivery_panel_sha256=delivery_panel_digest(conditions, seeds),
    )
    result = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
        seed=source["seed"], lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity, max_audio_hours=1.,
        track_cursors=True, independent_render_phase=True, delivery_conditions=conditions, case_seeds=seeds,
        resume=args.resume,
    )
    if result["completed"] != len(panel) or result["replay_exact"] != len(panel):
        raise ValueError("The registered response panel did not preserve exact replay across all cases")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "plan", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    for name in ("plan-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
