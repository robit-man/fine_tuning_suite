"""Render preregistered stock, zero, light and strong speech on one script split."""

from argparse import ArgumentParser
import importlib
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest


def run(args):
    root = args.root
    plan = read_pinned(root / "registration.json", args.registration_sha256)
    fit = read_pinned(args.fit / "summary.json", args.fit_sha256)
    source = read_pinned(root / "capture/source.json", args.source_sha256)
    audit = read_pinned(args.audit, source["audit_sha256"])
    approved_registrations = {fit["registration_sha256"], fit.get("additional_registration_sha256")}
    if (args.registration_sha256 not in approved_registrations
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["upstream_commit"] != audit["source_revision"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("The grading checkpoint uses a different original voice, model or script panel")
    verify_speech_assets(args.model, audit)
    punctuation = None
    if args.punctuation_fit is not None:
        punctuation = read_pinned(args.punctuation_fit, args.punctuation_fit_sha256)
        readiness = punctuation.get("kind") == "terminal_readiness_v1"
        if (punctuation["voice_sha256"] != source["voice_sha256"]
                or (readiness and not punctuation["qualifies_for_native_replay"])
                or (not readiness and punctuation["native_source_revision"] != source["upstream_commit"])):
            raise ValueError("Use a qualified terminal component for the same verified voice and native source")
    if source.get("weight_storage") == "host_embeddings_native_graph_precision":
        checkout = (args.upstream / "sophon_expressive").resolve()
        sys.path.insert(0, str(checkout))
        spec = importlib.import_module("talker220_model")
        if Path(spec.__file__).resolve() != checkout / "talker220_model.py":
            raise ValueError("Compact capture requires the audited Talker model source")
        use_host_embeddings(spec)
        keep_graph_weights_in_native_precision(spec, decoder=True)
    path = args.fit / "conditions.safetensors"
    if digest(path) != fit["checkpoint_sha256"]:
        raise ValueError("The grading checkpoint digest changed")
    vectors = load_file(path)["global_condition"]
    width = audit["representation"]["talker_hidden_width"]
    if vectors.shape != (len(fit["styles"]), 2, width) or not torch.isfinite(vectors).all():
        raise ValueError("Unexpected graded delivery conditions")
    panel, settings, seeds = [], {}, {}
    cases = [(index, case) for index, case in enumerate(plan["rows"]) if case["split"] == args.split]
    if not cases:
        raise ValueError(f"No graded cases registered for {args.split}")
    for index, case in cases:
        style = case["style"]
        if style not in fit["styles"]:
            raise ValueError(f"The fit lost the registered direction {style}")
        light, strong = vectors[fit["styles"].index(style)].float()
        for arm, condition in (("stock", None), ("zero", torch.zeros_like(light)), ("light", light),
                               ("strong", strong)):
            key = f"{case['id']}-{arm}"
            panel.append((key, "en", case["text"]))
            seeds[key] = source["seed"] + index
            settings[key] = condition
    delivery_sha = delivery_panel_digest(settings, seeds)
    identity = dict(source, arm="graded-held" if args.split == "dev" else "graded-fitting",
                    graded_split=args.split, delivery_panel_sha256=delivery_sha,
                    grading_fit_sha256=args.fit_sha256, overlay_sha256=fit["checkpoint_sha256"],
                    script_registration_sha256=args.registration_sha256)
    if punctuation is not None:
        identity["punctuation_fit_sha256"] = args.punctuation_fit_sha256
    result = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
        seed=source["seed"], lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
        max_audio_hours=.25 if args.split == "dev" else .5,
        track_cursors=True, track_advance=True, track_text_memory=True,
        independent_render_phase=True, delivery_conditions=settings, case_seeds=seeds,
        punctuation_fit=punctuation,
    )
    if result["completed"] != len(panel) or result["replay_exact"] != len(panel):
        raise ValueError("Native audio capture did not reproduce the entire registered split")
    keyed = {row["id"]: row for row in result["rows"]}
    identity_rows = []
    for _, case in cases:
        key = case["id"]
        stock, zero = keyed[f"{key}-stock"], keyed[f"{key}-zero"]
        stock_frames, zero_frames = [
            load_file(args.out / f"{arm['id']}.safetensors")["frames"] for arm in (stock, zero)
        ]
        identity_rows.append({
            "id": key, "style": case["style"], "text": case["text"],
            "zero_pcm_exact": stock["waveform_sha256"] == zero["waveform_sha256"],
            "zero_frames_exact": torch.equal(stock_frames, zero_frames),
        })
    write_json(args.out / "zero-identity.json", {"capture_sha256": digest(args.out / "summary.json"),
                                                "rows": identity_rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "fit", "audit", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "fit-sha256", "source-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--split", choices=("dev", "train"), default="dev")
    cli.add_argument("--punctuation-fit", type=Path)
    cli.add_argument("--punctuation-fit-sha256")
    args = cli.parse_args()
    if bool(args.punctuation_fit) != bool(args.punctuation_fit_sha256):
        cli.error("Supply the terminal component and its digest together")
    run(args)
