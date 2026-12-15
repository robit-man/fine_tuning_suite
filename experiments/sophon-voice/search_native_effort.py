"""Screen native conditioning proposals with original Talker waveforms."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import shutil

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
VALIDATION_CANDIDATE = "selected"
PROPOSALS = (BASELINE, "condition-forward", "condition-backward", "curvature-forward", "curvature-backward")
PARAMETERS = ("global_condition", "strength_curvature")
INPUTS = ("audit", "registration", "sources", "targets", "calibration", "previous", "guarded", "hold")
SELECTION = {"min_ordered_fraction_change": 0., "min_target_mae_reduction_db": 0.,
             "max_added_word_edits_at_each_strength_each_clock": 0}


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
    paths = {name: getattr(args, name) for name in INPUTS}
    inputs = {name: {"path": str(path.resolve()), "sha256": digest(path)} for name, path in paths.items()}
    prepare_panel(args.out, inputs)


def prepare_batch_review(args):
    basis = read_pinned(args.waveform_plan, args.waveform_plan_sha256)
    batch_plan = read_pinned(args.batch_plan, args.batch_plan_sha256)
    fit = read_pinned(args.fit_summary, args.fit_summary_sha256)
    inputs = basis["inputs"]
    batch_inputs = batch_plan["inputs"]
    planned = sorted(case for batch in batch_plan["batches"] for case in batch["cases"])
    if (basis.get("phase") is not None or basis["selection"] != SELECTION or not fit["best"]
            or fit["contract"]["plan_sha256"] != args.batch_plan_sha256
            or basis["styles"] != fit["styles"] or fit["optimizer_validation_audio_opened"] is not False
            or batch_plan["optimizer_validation_audio_opened"] is not False
            or sorted(row["id"] for row in basis["cases"]) != planned
            or [row["cases"] for row in fit["batches"]] != [batch["cases"] for batch in batch_plan["batches"]]
            or inputs["guarded"]["sha256"] != batch_inputs["guarded"]["sha256"]
            or inputs["registration"]["sha256"] != batch_inputs["optimizer"]["sha256"]
            or fit["initial_fit_sha256"] != inputs["guarded"]["sha256"]
            or fit["registration_sha256"] != inputs["registration"]["sha256"]
            or fit["audit_sha256"] != inputs["audit"]["sha256"]):
        raise ValueError("Require a selected batch candidate and its original fitting waveform registration")
    audit = read_asset(inputs["audit"])
    warm = checkpoint(Path(inputs["guarded"]["path"]), read_asset(inputs["guarded"]), audit)
    trained = checkpoint(args.fit_summary, fit, audit)
    bank = {BASELINE: tuple(warm[name] for name in PARAMETERS),
            VALIDATION_CANDIDATE: tuple(trained[name] for name in PARAMETERS)}
    changed = [style for idx, style in enumerate(fit["styles"])
               if any(not torch.equal(warm[kind][idx], trained[kind][idx]) for kind in PARAMETERS)]
    if (not changed or changed != fit["best"]["styles"]
            or any(fit["fitting_envelope"][style]["accepted"] is not True for style in changed)):
        raise ValueError("A waveform review may use only the condition updates selected by the complete fitting sweep")
    prepare_panel(args.out, inputs, bank=bank, review={"batch_plan_sha256": args.batch_plan_sha256,
                                                      "batch_fit_sha256": args.fit_summary_sha256,
                                                      "waveform_basis_sha256": args.waveform_plan_sha256,
                                                      "declared_changed_styles": changed})


def prepare_validation(args):
    root = args.fitting_root
    fitting = read_pinned(root / "search.json", args.search_sha256)
    decision = read_pinned(root / "fitting-decision.json", args.fitting_decision_sha256)
    acoustic = read_pinned(root / "acoustic.json", decision["acoustic_sha256"])
    registration = read_asset(fitting["inputs"]["registration"])
    paired = {row["case"] for row in read_asset(fitting["inputs"]["targets"])["rows"]}
    fitting_ids = [row["id"] for row in fitting["cases"]]
    if (fitting.get("phase") is not None or fitting["selection"] != SELECTION
            or decision["search_sha256"] != args.search_sha256 or acoustic["search_sha256"] != args.search_sha256
            or sorted(fitting_ids) != sorted(paired & set(registration["groups"]["train"]))
            or acoustic["cases"] != len(fitting_ids) or acoustic["recordings"] != len(fitting["trials"])
            or acoustic["zero_misses"] or set(decision["selected"]) != set(fitting["styles"])):
        raise ValueError("Validation requires the original sealed fitting search and decision")
    changed = [style for style in fitting["styles"] if decision["selected"][style] != BASELINE]
    if not changed:
        raise ValueError("No fitting proposal passed both word clocks")
    if set(changed) != set(decision["updated_styles"]) or any(
        decision["selected"][style] not in acoustic["shortlist"][style]
        or not decision["lexical"][style][decision["selected"][style]]["passed"]
        for style in changed
    ):
        raise ValueError("Only the fitting-stage winners may enter optimizer validation")
    for name, receipt in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
        read_pinned(root / receipt, decision["word_receipts"][name])
    path = root / "proposals.safetensors"
    if digest(path) != fitting["proposals_sha256"]:
        raise ValueError("The rendered proposal bank changed after fitting")
    tensors = load_file(path)
    bank = {BASELINE: tuple(tensors[f"{BASELINE}.{kind}"] for kind in PARAMETERS)}
    bank[VALIDATION_CANDIDATE] = tuple(torch.stack([
        tensors[f"{decision['selected'][style]}.{kind}"][index]
        for index, style in enumerate(fitting["styles"])
    ]) for kind in PARAMETERS)
    validation = {"phase": "optimizer-validation", "fitting_search_sha256": args.search_sha256,
                  "fitting_decision_sha256": args.fitting_decision_sha256, "chosen_by_style": decision["selected"],
                  "changed_styles": changed}
    prepare_panel(args.out, fitting["inputs"], bank=bank, validation=validation)


def prepare_panel(out, inputs, *, bank=None, validation=None, review=None):
    audit, registration, sources, targets, calibration, previous, guarded, hold = (
        read_asset(inputs[name]) for name in INPUTS
    )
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
    if bank is None:
        bank = proposals(checkpoint(Path(inputs["previous"]["path"]), previous, audit),
                         checkpoint(Path(inputs["guarded"]["path"]), guarded, audit))
    paired = {row["case"]: row for row in targets["rows"]}
    optimizer = {split: sorted(key for key in keys if key in paired) for split, keys in registration["groups"].items()}
    if (sum(map(len, optimizer.values())) != len(paired) or len(paired) != len(targets["rows"])
            or any(not cases for cases in optimizer.values())):
        raise ValueError("The effort targets must cover two disjoint registered cohorts")
    protected = [row for cohort in hold["cohorts"].values() for row in cohort]
    for field, held_field in (("actor", "speaker"), ("script_sha256", "script_sha256")):
        fitting_values = {paired[key][field] for key in optimizer["train"]}
        held_values = {paired[key][field] for key in optimizer["validation"]}
        if fitting_values & held_values or (fitting_values | held_values) & {row[held_field] for row in protected}:
            raise ValueError("Effort fitting, validation and independent qualification must be disjoint")
    original = {item["id"]: item for item in sources["cases"]}
    styles = guarded["styles"]
    cases = []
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
            if split == ("validation" if validation is not None else "train"):
                cases.append((row, reference))
    write_trial_plan(out, inputs, bank, styles, cases, len(optimizer["validation"]), validation=validation, review=review)


def write_trial_plan(out, inputs, bank, styles, examples, validation_count, *, validation=None, review=None):
    """Bind registered conditions to exact source text and common per-script seeds."""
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

    for row, reference in examples:
        index = styles.index(row["style"])
        stock = add_trial(reference, None)
        # Maintain a distinct zero rendering with the strength operator used by every registered curve.
        zero = add_trial(reference, apply_strength(bank[BASELINE][0][index], 0.))
        arms = {name: {str(grade): add_trial(reference, apply_strength(condition[index], grade / 100, curve[index]))
                       for grade in STRENGTHS} for name, (condition, curve) in bank.items()}
        case = {"id": row["case"], "style": row["style"], "script_sha256": row["script_sha256"],
                "actor": row["actor"], "stock": stock, "zero": zero, "arms": arms,
                "target_effort_delta_db": row["waveform_effort_delta_db"]}
        if "target_duration_ratio" in row:
            case["target_duration_ratio"] = row["target_duration_ratio"]
        cases.append(case)

    out.mkdir(mode=0o700)
    write_json(out / "panel.json", panel)
    save_file(vectors, out / "vectors.safetensors")
    save_file({f"{name}.{kind}": vector.clone() for name, pair in bank.items()
               for kind, vector in zip(PARAMETERS, pair, strict=True)}, out / "proposals.safetensors")
    write_json(out / "search.json", {
        "scope": ("Original emitted PCM comparison on all paired optimizer-validation examples" if validation
                  else "Original emitted PCM review of the registered batch fitting candidate" if review
                  else "Fitting-only control-space search scored in the original emitted PCM"),
        "inputs": inputs, "panel_sha256": digest(out / "panel.json"),
        "vectors_sha256": digest(out / "vectors.safetensors"),
        "proposals_sha256": digest(out / "proposals.safetensors"),
        "delivery_panel_sha256": delivery_panel_digest({uid: vectors.get(uid) for uid in trials}, seeds),
        "styles": styles, "strengths": list(STRENGTHS), "proposals": list(bank),
        "optimizer_validation_count": validation_count,
        "optimizer_validation_audio_opened": bool(validation and validation.get("optimizer_validation_audio_opened")),
        "trials": trials, "seeds": seeds, "cases": cases,
        "selection": SELECTION, **(validation or {}), **(review or {}),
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


def seal_validation(args):
    root = args.root
    plan = read_pinned(root / "search.json", args.search_sha256)
    decision_path = root / "validation-decision.json"
    decision = read_pinned(decision_path, args.validation_decision_sha256)
    required_gates = {"zero_pcm", "effort", "ctc_words", "whisper_words"}
    if (plan.get("phase") != "optimizer-validation" or decision["search_sha256"] != args.search_sha256
            or decision["chosen_by_style"] != plan["chosen_by_style"]
            or decision["changed_styles"] != plan["changed_styles"] or not plan["changed_styles"]
            or decision["cases"] != plan["optimizer_validation_count"]
            or decision["gates"].keys() != required_gates
            or any(value is not True for value in decision["gates"].values())
            or decision["passed_optimizer_validation"] is not True):
        raise ValueError("A complete passing optimizer-validation decision is required")
    acoustic = read_pinned(root / "acoustic.json", decision["acoustic_sha256"])
    if (acoustic["search_sha256"] != args.search_sha256 or acoustic["cases"] != len(plan["cases"])
            or acoustic["zero_misses"]):
        raise ValueError("The validation decision differs from the emitted waveform receipt")
    for name, receipt in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
        read_pinned(root / receipt, decision["word_receipts"][name])
    path = root / "proposals.safetensors"
    if digest(path) != plan["proposals_sha256"]:
        raise ValueError("The validated parameter bank changed")
    tensors = load_file(path)
    registration = plan["inputs"]["registration"]
    read_asset(registration)
    parent = read_asset(plan["inputs"]["guarded"])
    args.out.mkdir(mode=0o700)
    fit = args.out / "fit"
    fit.mkdir(mode=0o700)
    registration_path = args.out / "registration.json"
    shutil.copyfile(registration["path"], registration_path)
    condition_path = fit / "conditions.safetensors"
    save_file({kind: tensors[f"{VALIDATION_CANDIDATE}.{kind}"] for kind in PARAMETERS}, condition_path)
    summary_path = fit / "summary.json"
    write_json(summary_path, {
        "scope": "Optimizer-validated conditioning candidate for independent development qualification",
        "audit_sha256": plan["inputs"]["audit"]["sha256"], "registration_sha256": registration["sha256"],
        "voice_sha256": parent["voice_sha256"], "styles": plan["styles"], "seed": parent["seed"],
        "graded_latent_strengths": [grade / 100 for grade in plan["strengths"]],
        "initial_fit_sha256": plan["inputs"]["guarded"]["sha256"],
        "fitting_search_sha256": plan["fitting_search_sha256"],
        "fitting_decision_sha256": plan["fitting_decision_sha256"],
        "validation_search_sha256": args.search_sha256,
        "best": {"condition_sha256": digest(condition_path), "optimizer_validation_sha256": args.validation_decision_sha256,
                 "changed_styles": plan["changed_styles"]},
    })
    preflight = args.out / "preflight.json"
    write_json(preflight, {
        "eligible": True, "fresh_held_registration_sha256": plan["inputs"]["hold"]["sha256"],
        "optimizer_validation_sha256": args.validation_decision_sha256,
        "validation_search_sha256": args.search_sha256,
        "independent_audio_opened": False,
    })
    evidence = (registration_path, condition_path, summary_path, preflight, decision_path, root / "search.json")
    with (args.out / "fit-evidence.sha256").open("x", encoding="utf-8") as stream:
        for item in evidence:
            stream.write(f"{digest(item)}  {item.resolve()}\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("prepare")
    for name in (*INPUTS, "out"):
        register.add_argument(f"--{name}", type=Path, required=True)
    validation = commands.add_parser("prepare-validation")
    validation.add_argument("--fitting-root", type=Path, required=True)
    validation.add_argument("--out", type=Path, required=True)
    validation.add_argument("--search-sha256", required=True)
    validation.add_argument("--fitting-decision-sha256", required=True)
    batch_review = commands.add_parser("prepare-batch-review")
    batch_review.add_argument("--out", type=Path, required=True)
    for name in ("waveform-plan", "batch-plan", "fit-summary"):
        batch_review.add_argument(f"--{name}", type=Path, required=True)
        batch_review.add_argument(f"--{name}-sha256", required=True)
    capture = commands.add_parser("render")
    for name in ("model", "upstream", "root"):
        capture.add_argument(f"--{name}", type=Path, required=True)
    capture.add_argument("--search-sha256", required=True)
    capture.add_argument("--gpu", required=True)
    capture.add_argument("--memory-mib", type=int, required=True)
    capture.add_argument("--resume", action="store_true")
    seal = commands.add_parser("seal-validation")
    seal.add_argument("--root", type=Path, required=True)
    seal.add_argument("--out", type=Path, required=True)
    seal.add_argument("--search-sha256", required=True)
    seal.add_argument("--validation-decision-sha256", required=True)
    options = parser.parse_args()
    {"prepare": prepare, "prepare-batch-review": prepare_batch_review, "prepare-validation": prepare_validation, "render": render,
     "seal-validation": seal_validation}[options.command](options)
