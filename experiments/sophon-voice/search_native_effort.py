"""Screen native conditioning proposals with original Talker waveforms."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.affect_strength import apply_strength
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import (
    capture_targets, delivery_condition_digest, delivery_panel_digest, read_panel,
)


STRENGTHS = (50, 100, 150)
BASELINE = "guarded"
PROPOSALS = (BASELINE, "condition-forward", "condition-backward", "curvature-forward", "curvature-backward")


def read_asset(asset):
    return read_pinned(Path(asset["path"]), asset["sha256"])


def checkpoint(summary_path, summary, audit):
    path = summary_path.with_name("conditions.safetensors")
    if (not summary["best"] or digest(path) != summary["best"]["condition_sha256"]
            or summary["voice_sha256"] != audit["conditioning"]["sha256"]):
        raise ValueError("The native condition differs from the registered checkpoint or voice")
    tensors = load_file(path)
    expected = (len(summary["styles"]), audit["representation"]["talker_hidden_width"])
    if any(tensor.shape != expected or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
           for tensor in tensors.values()):
        raise ValueError("Native checkpoints must preserve the original conditioning geometry")
    return tensors


def proposals(previous, guarded):
    condition = guarded["global_condition"]
    curvature = guarded["strength_curvature"]
    direction = condition - previous["global_condition"]
    norm = direction.norm(dim=1, keepdim=True)
    independent = curvature - (curvature * direction).sum(1, keepdim=True) * direction / norm.square()
    independent_norm = independent.norm(dim=1, keepdim=True)
    if not ((norm > 0) & (independent_norm > 0)).all():
        raise ValueError("Search needs two measured directions from the guarded native fit")
    curvature_step = independent * (norm / independent_norm)
    return {
        BASELINE: (condition, curvature),
        "condition-forward": (condition + direction, curvature),
        "condition-backward": (condition - direction, curvature),
        "curvature-forward": (condition, curvature + curvature_step),
        "curvature-backward": (condition, curvature - curvature_step),
    }


def prepare(args):
    paths = {name: getattr(args, name) for name in
             ("audit", "registration", "sources", "targets", "calibration", "previous", "guarded", "hold")}
    inputs = {name: {"path": str(path.resolve()), "sha256": digest(path)} for name, path in paths.items()}
    audit, registration, sources, targets, calibration, previous, guarded, hold = map(read_asset, inputs.values())
    if (targets["native_registration_sha256"] != inputs["registration"]["sha256"]
            or targets["frozen_hold_sha256"] != inputs["hold"]["sha256"]
            or targets["calibration_sha256"] != inputs["calibration"]["sha256"]
            or not calibration["accepted_for_native_gradient_preflight"]
            or guarded["initial_fit_sha256"] != inputs["previous"]["sha256"]
            or guarded["graded_latent_strengths"] != [.5, 1., 1.5]
            or previous["styles"] != guarded["styles"]
            or any(fit["audit_sha256"] != inputs["audit"]["sha256"]
                   or fit["registration_sha256"] != inputs["registration"]["sha256"] for fit in (previous, guarded))):
        raise ValueError("Use one original Talker, paired optimizer split and guarded checkpoint lineage")
    bank = proposals(checkpoint(args.previous, previous, audit), checkpoint(args.guarded, guarded, audit))
    paired = {row["case"]: row for row in targets["rows"]}
    optimizer = {split: sorted(key for key in keys if key in paired) for split, keys in registration["groups"].items()}
    if (sum(map(len, optimizer.values())) != len(paired) or len(paired) != len(targets["rows"])
            or any(not cases for cases in optimizer.values())):
        raise ValueError("The effort targets must cover two disjoint registered cohorts")
    protected = [row for cohort in hold["cohorts"].values() for row in cohort]
    for field, held_field in (("actor", "speaker"), ("script_sha256", "script_sha256")):
        fitting, validation = ({paired[key][field] for key in optimizer[split]} for split in ("train", "validation"))
        if fitting & validation or (fitting | validation) & {row[held_field] for row in protected}:
            raise ValueError("Effort fitting, validation and independent qualification must be disjoint")
    original = {item["id"]: item for item in sources["cases"]}
    styles = guarded["styles"]
    panel, vectors, trials, seeds, cached, cases = [], {}, {}, {}, {}, []

    def add_trial(reference, vector):
        condition = delivery_condition_digest(vector) if vector is not None else None
        key = reference["id"], condition
        if key not in cached:
            uid = f"take-{len(panel) + 1:05}"
            cached[key] = uid
            panel.append([uid, "en", reference["text"]])
            seeds[uid] = int.from_bytes(sha256(f"native-effort-search/{key[0]}".encode()).digest()[:7], "big")
            if vector is not None:
                vectors[uid] = vector.contiguous()
            trials[uid] = {"source_case": reference["id"], "condition_sha256": condition}
        return cached[key]

    for split, identities in optimizer.items():
        for key in identities:
            row = paired[key]
            link = registration["links"][key]
            reference = original[row["native_reference"]]
            identity = (split, row["style"], row["actor"], row["script_sha256"], row["native_reference"])
            registered = (link["split"], link["style"], link["speaker_id"], link["text_sha256"], link["native_reference"])
            if ((row["split"], *identity[1:]) != identity or identity != registered
                    or (reference["speaker"], reference["script_sha256"]) != identity[2:4]):
                raise ValueError(f"Paired utterance or split changed for {key}")
            if split != "train":
                continue
            index = styles.index(row["style"])
            stock = add_trial(reference, None)
            zero = add_trial(reference, apply_strength(bank[BASELINE][0][index], 0.))
            arms = {name: {str(grade): add_trial(reference, apply_strength(condition[index], grade / 100, curve[index]))
                           for grade in STRENGTHS} for name, (condition, curve) in bank.items()}
            cases.append({"id": key, "style": row["style"], "script_sha256": row["script_sha256"],
                          "actor": row["actor"], "stock": stock, "zero": zero, "arms": arms,
                          "target_effort_delta_db": row["waveform_effort_delta_db"]})

    args.out.mkdir(mode=0o700)
    write_json(args.out / "panel.json", panel)
    save_file(vectors, args.out / "vectors.safetensors")
    save_file({f"{name}.{kind}": vector.clone() for name, pair in bank.items()
               for kind, vector in zip(("global_condition", "strength_curvature"), pair, strict=True)},
              args.out / "proposals.safetensors")
    write_json(args.out / "search.json", {
        "scope": "Fitting-only control-space search scored in the original emitted PCM",
        "inputs": inputs, "panel_sha256": digest(args.out / "panel.json"),
        "vectors_sha256": digest(args.out / "vectors.safetensors"),
        "proposals_sha256": digest(args.out / "proposals.safetensors"),
        "delivery_panel_sha256": delivery_panel_digest({uid: vectors.get(uid) for uid in trials}, seeds),
        "styles": styles, "strengths": list(STRENGTHS), "proposals": list(PROPOSALS),
        "optimizer_validation_count": len(optimizer["validation"]), "optimizer_validation_audio_opened": False,
        "trials": trials, "seeds": seeds, "cases": cases,
        "selection": {"min_ordered_fraction_change": 0., "min_target_mae_reduction_db": 0.,
                      "max_added_word_edits_at_each_strength_each_clock": 0},
    })


def render(args):
    plan = read_pinned(args.root / "search.json", args.search_sha256)
    panel = read_panel(args.root / "panel.json", plan["panel_sha256"])
    audit = read_asset(plan["inputs"]["audit"])
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The original Talker sources changed")
    verify_speech_assets(args.model, audit)
    path = args.root / "vectors.safetensors"
    if digest(path) != plan["vectors_sha256"]:
        raise ValueError("The sealed conditioning proposals changed")
    vectors = load_file(path)
    conditions = {key: vectors.get(key) for key in plan["trials"]}
    if set(vectors) - set(conditions):
        raise ValueError("Unexpected native condition in the render panel")
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    summary = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=args.root / "render", panel=panel,
        seed=20261214, lease_gpu=args.gpu, memory_mib=args.memory_mib,
        identity={"search_sha256": args.search_sha256, "delivery_panel_sha256": plan["delivery_panel_sha256"],
                  "audit_sha256": plan["inputs"]["audit"]["sha256"], "panel_sha256": plan["panel_sha256"],
                  "voice_sha256": audit["conditioning"]["sha256"]},
        max_audio_hours=8., resume=args.resume, independent_render_phase=True,
        delivery_conditions=conditions, case_seeds=plan["seeds"],
    )
    if summary["completed"] != len(panel) or summary["replay_exact"] != len(panel):
        raise ValueError("Native fit proposals require complete byte-exact source replays")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("prepare")
    for name in ("audit", "registration", "sources", "targets", "calibration", "previous", "guarded", "hold", "out"):
        register.add_argument(f"--{name}", type=Path, required=True)
    capture = commands.add_parser("render")
    for name in ("model", "upstream", "root"):
        capture.add_argument(f"--{name}", type=Path, required=True)
    capture.add_argument("--search-sha256", required=True)
    capture.add_argument("--gpu", required=True)
    capture.add_argument("--memory-mib", type=int, required=True)
    capture.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    (prepare if options.command == "prepare" else render)(options)
