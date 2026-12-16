"""Capture paired generated histories for lexical rehearsal on training scripts."""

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


GRADES = ("low", "medium", "high")
CURRENT_ARMS = tuple(f"current-{grade}" for grade in GRADES)
ARMS = ("stock", *(f"reference-{grade}" for grade in GRADES), *CURRENT_ARMS)
CALIBRATION_FAMILIES = ("mid-repair", "word-delta", "expanded")
CALIBRATION_ARMS = tuple(f"{family}-{grade}" for family in CALIBRATION_FAMILIES for grade in GRADES)
ANCHOR_FRACTIONS = (.20, .35, .50, .65, .80)
ANCHOR_ARMS = tuple(f"high-{amount * 100:03.0f}" for amount in ANCHOR_FRACTIONS) + ("current-high",)


def calibration_vectors(reference, current, repaired):
    """Propose complete native conditions from previously fitted trajectories."""
    repaired_delta = repaired - current
    return dict(zip(CALIBRATION_ARMS, (
        *torch.lerp(reference, repaired, .5),
        *(reference + .5 * repaired_delta),
        *(reference * reference.new_tensor([.8, 1.15, 1.4]).unsqueeze(-1)),
    ), strict=True))


def anchored_vectors(high):
    """Sample weaker conditions along the same cue direction as the fitted high setting."""
    return dict(zip(ANCHOR_ARMS, (*(high * fraction for fraction in ANCHOR_FRACTIONS), high), strict=True))


def read_conditions(record, root, plan, protected, width):
    metadata = root / record["fit"]
    fit = read_pinned(metadata, record["sha256"])
    weights = metadata.with_name("conditions.safetensors")
    if (fit["plan_sha256"] != plan["source_response_plan_sha256"]
            or fit["parent_fit_sha256"] != plan["fit_sha256"]
            or fit["protected_held_scripts"] != sorted(protected)
            or fit["grades"] != list(GRADES) or digest(weights) != fit["conditions_sha256"]):
        raise ValueError("Rehearsal requires the two pinned graded checkpoints and their protected scripts")
    conditions = load_file(weights)["global_condition"]
    styles = fit["styles"]
    if len(styles) != len(set(styles)) or conditions.shape != (len(styles), len(GRADES), width):
        raise ValueError("Unexpected native training condition geometry")
    if not torch.isfinite(conditions).all():
        raise ValueError("Native training conditions must be finite")
    return dict(zip(styles, conditions.float(), strict=True)), fit["conditions_sha256"]


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    registration = read_pinned(args.parent / "registration.json", plan["registration_sha256"])
    source = read_pinned(args.parent / "capture/source.json", plan["stock_source_sha256"])
    audit = read_pinned(args.audit, source["audit_sha256"])
    guard = read_pinned(args.punctuation_fit, plan["punctuation_fit_sha256"])
    cases = [row for row in registration["rows"] if row["split"] == "train"]
    protected = {row["id"] for row in registration["rows"] if row["split"] == "dev"}
    arms = tuple(plan["arms"])
    current_only = bool(arms) and arms == tuple(arm for arm in CURRENT_ARMS if arm in arms)
    if (plan["cases"] != {"train": [row["id"] for row in cases]}
            or (arms not in (ARMS, CALIBRATION_ARMS, ANCHOR_ARMS) and not current_only)
            or protected.intersection(plan["cases"]["train"])):
        raise ValueError("Generated rehearsal must cover only the full registered training split")
    if (source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["upstream_commit"] != audit["source_revision"]
            or source["weight_storage"] != "host_embeddings_native_graph_precision"
            or guard["voice_sha256"] != source["voice_sha256"]
            or guard["native_source_revision"] != source["upstream_commit"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Use the same original Talker, voice and released punctuation component in all arms")
    verify_speech_assets(args.model, audit)
    width = audit["representation"]["talker_hidden_width"]
    reference, reference_sha = read_conditions(plan["reference"], args.reference_root, plan, protected, width)
    current, current_sha = read_conditions(plan["current"], args.current_root, plan, protected, width)
    calibration = arms == CALIBRATION_ARMS
    if calibration:
        if args.repaired_root is None:
            raise ValueError("Emitted calibration requires the pinned repaired checkpoint")
        repaired, repaired_sha = read_conditions(plan["repaired"], args.repaired_root, plan, protected, width)
    checkout = (args.upstream / "sophon_expressive").resolve()
    sys.path.insert(0, str(checkout))
    spec = importlib.import_module("talker220_model")
    if Path(spec.__file__).resolve() != checkout / "talker220_model.py":
        raise ValueError("Compact capture requires the audited Talker checkout")
    use_host_embeddings(spec)
    keep_graph_weights_in_native_precision(spec, decoder=True)
    indices = {row["id"]: index for index, row in enumerate(registration["rows"])}
    panel, conditions, seeds = [], {}, {}
    for row in cases:
        script, style = row["id"], row["style"]
        if calibration:
            vectors = calibration_vectors(reference[style], current[style], repaired[style]).values()
        elif arms == ANCHOR_ARMS:
            vectors = anchored_vectors(current[style][-1]).values()
        elif current_only:
            vectors = (current[style][CURRENT_ARMS.index(arm)] for arm in arms)
        else:
            vectors = (None, *reference[style], *current[style])
        for arm, vector in zip(arms, vectors, strict=True):
            key = f"{script}-{arm}"
            panel.append((key, "en", row["text"]))
            conditions[key] = vector
            seeds[key] = source["seed"] + indices[script]
    identity = {key: source[key] for key in ("audit_sha256", "voice_sha256", "upstream_commit", "model", "weight_storage")}
    identity.update({"response_plan_sha256": args.plan_sha256, "response_split": "train", "arms": list(arms),
                     "panel_sha256": sha256(json.dumps(panel, ensure_ascii=False).encode()).hexdigest(),
                     "reference_conditions_sha256": reference_sha, "current_conditions_sha256": current_sha,
                     "punctuation_fit_sha256": plan["punctuation_fit_sha256"],
                     "delivery_panel_sha256": delivery_panel_digest(conditions, seeds)})
    if calibration:
        identity["repaired_conditions_sha256"] = repaired_sha
    result = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel, seed=source["seed"],
        lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity, max_audio_hours=1.,
        track_cursors=True, track_text_memory=True, independent_render_phase=True,
        delivery_conditions=conditions, case_seeds=seeds, track_advance=True, punctuation_fit=guard,
        resume=args.resume,
    )
    if result["completed"] != len(panel) or result["replay_exact"] != len(panel):
        raise ValueError("All training WAVs must complete and replay byte for byte")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "parent", "reference-root", "current-root", "audit", "model", "upstream", "out", "punctuation-fit"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--repaired-root", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
