"""Review learned conditions on the reserved native optimizer cases."""

from math import isclose
from pathlib import Path

from safetensors.torch import load_file, save
import torch

from audit_opening_breath import read_pinned
from hift_reference_oracle import sha256, verify
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json


CONTRACT_FIELDS = (
    "audit_sha256", "targets_sha256", "registration_sha256", "styles", "groups", "native_model_revision",
    "voice_sha256", "pitch_targets_sha256", "initial_fit_sha256", "native_lexical_replay_sha256",
)
PHRASE_FIELDS = ("loss", "pitch_mae_st", "phrase_voiced_error", "phrase_energy_error_db")
PHRASE_CONTRACT_FIELDS = (
    "phrase_fit_sha256", "phrase_loss_weight", "pitch_source_sha256", "pitch_loss_weight",
    "torch_version", "cuda_capability",
)
STYLE_MIXES = ((.25, 0.), (.5, 0.), (1., 0.), (0., .25), (0., .5), (0., 1.), (.25, .25), (.5, .5))


def qualifies(candidate, parent):
    return (candidate["loss"] < parent["loss"] and candidate["pitch_mae_st"] < parent["pitch_mae_st"]
            and candidate["pitch_material_mae_st"] < parent["pitch_material_mae_st"]
            and candidate["pitch_near_mean_abs_shift_st"] <= parent["pitch_near_mean_abs_shift_st"])


def endpoint_conditions(item, contract, model, controls, fields):
    path = Path(item["path"])
    verify(path, item["sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    endpoint = state["contract"]
    if any(endpoint[key] != contract[key] for key in (*CONTRACT_FIELDS, *fields)):
        raise ValueError(f"endpoint does not share the frozen native optimizer contract: {item['name']}")
    if "phrase_fit_sha256" in contract:
        verify(Path(item["phrase_source"]), endpoint["phrase_source_sha256"])
    progress = state["progress"]
    if progress["epoch"] != endpoint["epochs_planned"] or progress["step"] != 0 or not progress["history"]:
        raise ValueError(f"endpoint is not a completed optimizer epoch: {item['name']}")
    controls.load_state_dict(state["controls"], strict=True)
    vectors = controls(model)
    if not torch.isfinite(vectors).all():
        raise ValueError(f"endpoint contains nonfinite native conditions: {item['name']}")
    return vectors, progress


def phrase_arms(item_a, item_b, fractions, contract, model, controls):
    left, left_progress = endpoint_conditions(item_a, contract, model, controls, PHRASE_CONTRACT_FIELDS)
    right, right_progress = endpoint_conditions(item_b, contract, model, controls, PHRASE_CONTRACT_FIELDS)
    arms = []
    for fraction in (0, *fractions, 1):
        arm = {
            "arm": f"arm-{len(arms) + 1}", "from": item_a["name"], "to": item_b["name"],
            "from_sha256": item_a["sha256"], "to_sha256": item_b["sha256"], "fraction": fraction,
        }
        arms.append(arm)
    candidates = {arm["arm"]: torch.lerp(left, right, arm["fraction"]) for arm in arms}
    return arms, candidates, (left_progress, right_progress)


def verify_phrase_controls(scores, arms, progress):
    left, right = progress
    checks = [
        ("parent", left["baseline"]), ("parent", right["baseline"]),
        (arms[0]["arm"], left["history"][-1]), (arms[-1]["arm"], right["history"][-1]),
    ]
    for name, archived in checks:
        if not all(isclose(scores[name][key], archived[key], rel_tol=1e-6, abs_tol=1e-6) for key in PHRASE_FIELDS):
            raise ValueError(f"{name} does not reproduce its archived phrase loss and error measurements")


def phrase_improves(candidate, parent, fields=PHRASE_FIELDS):
    return all(candidate[key] < parent[key] for key in fields)


def fit_phrase_fraction(cases, arms, candidates, score):
    scores = score(candidates, subset=cases, phase="phrase-blend-training")
    parent = scores["parent"]
    fitted = [{**arm, "metrics": scores[arm["arm"]], "admitted": phrase_improves(scores[arm["arm"]], parent)}
              for arm in arms]
    selection = min((arm for arm in fitted[1:-1] if arm["admitted"]),
                    key=lambda arm: arm["metrics"]["loss"], default=None)
    return {"baseline": parent, "arms": fitted, "selection": selection}


def review_style_conditions(args, registration, contract, model, controls, score, training_keys):
    """Fit a condition mixture per existing style, then qualify the assembled table once."""
    styles = contract["styles"]
    fitting, probes = (registration[key] for key in ("fit_by_style", "probe_by_style"))
    data = read_pinned(args.registration, contract["registration_sha256"])
    links = data["links"]
    endpoints = registration["endpoints"]
    if ("phrase_fit_sha256" not in contract or registration["parent_fit_sha256"] != contract["initial_fit_sha256"]
            or len(endpoints) != 2 or len({item["sha256"] for item in endpoints}) != 2
            or len({item["name"] for item in endpoints}) != 2
            or any(set(by_style) != set(styles) or any(not cases for cases in by_style.values())
                   for by_style in (fitting, probes))):
        raise ValueError("Style mixture fitting needs the original native phrase contract and two learned endpoints")
    grouped = [(style, cases) for by_style in (fitting, probes) for style, cases in by_style.items()]
    cases = [key for _, cases in grouped for key in cases]
    if (not set(cases) <= set(training_keys) or len(cases) != len({links[key]["text_sha256"] for key in cases})
            or any(links[key]["style"] != style for style, cases in grouped for key in cases)):
        raise ValueError("Mixture fitting and transfer probes must use distinct original training scripts in their native style")

    parent = controls(model)
    loaded = [endpoint_conditions(item, contract, model, controls, PHRASE_CONTRACT_FIELDS) for item in endpoints]
    (left, left_progress), (right, right_progress) = loaded
    grid = {f"mix-{index}": weights for index, weights in enumerate(STYLE_MIXES, 1)}
    candidates = {name: parent + a * (left - parent) + b * (right - parent) for name, (a, b) in grid.items()}
    all_arms = {"parent": parent, **candidates}
    fitted = parent.clone()
    selections = {}
    for index, style in enumerate(styles):
        scores = score(all_arms, subset=fitting[style], phase="phrase-style-selection", allow_unmeasured_pitch=True)
        pitch_measured = "pitch_mae_st" in scores["parent"]
        if any(("pitch_mae_st" in measured) != pitch_measured for measured in scores.values()):
            raise ValueError("The style mixture arms must have identical pitch availability")
        fields = PHRASE_FIELDS if pitch_measured else tuple(key for key in PHRASE_FIELDS if key != "pitch_mae_st")
        choices = [name for name in candidates if phrase_improves(scores[name], scores["parent"], fields)]
        chosen = min(choices, key=lambda name: scores[name]["loss"], default="parent")
        fitted[index] = all_arms[chosen][index]
        selections[style] = {"arm": chosen, "weights": grid.get(chosen, (0., 0.)), "fields": fields, "scores": scores}
        _json(args.out / "style-selection-progress.json", selections)
        print(f"phrase-style-selected {index + 1}/{len(styles)} {style} {chosen}", flush=True)

    report = {**contract, "epochs": [], "review": [], "best": None, "style_selection": selections,
              "review_source_sha256": sha256(Path(__file__))}
    if any(choice["arm"] != "parent" for choice in selections.values()):
        transfer = score({"parent": parent, "fitted": fitted}, subset=[key for keys in probes.values() for key in keys],
                         phase="phrase-style-transfer")
        transferred = phrase_improves(transfer["fitted"], transfer["parent"])
        report["training_transfer"] = {"scores": transfer, "admitted": transferred}
        if transferred:
            scores = score({"parent": parent, "left": left, "right": right, "fitted": fitted},
                           phase="phrase-style-validation")
            verify_phrase_controls(scores, [{"arm": "left"}, {"arm": "right"}], (left_progress, right_progress))
            report["baseline"] = scores["parent"]
            report["review"] = [{"arm": name, "metrics": metrics, "admitted": phrase_improves(metrics, scores["parent"])}
                                for name, metrics in scores.items() if name != "parent"]
            if phrase_improves(scores["fitted"], scores["parent"]):
                path = args.out / "conditions.safetensors"
                _atomic(path, lambda file: file.write(save({"global_condition": fitted.cpu().contiguous()})))
                report["best"] = {"metrics": scores["fitted"], "condition_sha256": sha256(path)}
                _json(args.out / "best.json", report["best"])
    _json(args.out / "summary.json", report)


def review_waveform_conditions(args, registration, contract, model, controls, score):
    original = read_pinned(args.registration, contract["registration_sha256"])
    guard = registration["guard"]
    result = read_pinned(Path(guard["path"]), guard["sha256"])
    plan_pin, proposal_pin = registration["guard_plan"], registration["proposal"]
    plan = read_pinned(Path(plan_pin["path"]), plan_pin["sha256"])
    proposal = read_pinned(Path(proposal_pin["path"]), proposal_pin["sha256"])
    source = result["contract"]
    same = ("audit_sha256", "styles", "native_model_revision", "voice_sha256", "initial_fit_sha256")
    if ("phrase_fit_sha256" not in contract or any(source[key] != contract[key] for key in same)
            or result["admit_optimizer_validation"] is not True or result.get("unsupported_styles")
            or not 0 < result["styles_passed"] == result["styles_proposed"]
            or source != proposal["contract"] or result["proposal_sha256"] != proposal_pin["sha256"]
            or source["phrase_waveform_guard_sha256"] != plan_pin["sha256"]
            or plan["protected_optimizer_validation"] != original["groups"]["validation"]):
        raise ValueError("Waveform optimizer review requires the original reserved split and a complete transfer pass")
    delta_pin = registration["deltas"]
    if delta_pin["sha256"] != proposal["proposal_deltas_sha256"]:
        raise ValueError("The candidate must use the sealed proposal deltas")
    path = Path(delta_pin["path"])
    verify(path, delta_pin["sha256"])
    parent = controls(model)
    delta = load_file(path)["delta"].to(parent)
    if delta.shape != parent.shape or not torch.isfinite(delta).all():
        raise ValueError("The waveform proposal changed the native condition geometry")
    selected = {style for style, row in result["rows"].items() if row["selected"] and row["passed"]}
    active = {style for style, row in zip(contract["styles"], delta, strict=True) if torch.count_nonzero(row)}
    if active != selected:
        raise ValueError("Waveform candidate updates do not match the transfer-qualified styles")
    fitted = parent + delta
    scores = score({"parent": parent, "guarded": fitted}, phase="phrase-waveform-validation")
    baseline, candidate = scores["parent"], scores["guarded"]
    admitted = phrase_improves(candidate, baseline) and candidate["replay_code_loss"] <= baseline["replay_code_loss"]
    report = {**contract, "epochs": [], "baseline": baseline, "review": [{"arm": "guarded", "metrics": candidate,
              "admitted": admitted}], "best": None, "guard_result_sha256": guard["sha256"],
              "guarded_styles": sorted(selected), "review_source_sha256": sha256(Path(__file__))}
    if admitted:
        destination = args.out / "conditions.safetensors"
        _atomic(destination, lambda file: file.write(save({"global_condition": fitted.cpu().contiguous()})))
        report["best"] = {"metrics": candidate, "condition_sha256": sha256(destination)}
        _json(args.out / "best.json", report["best"])
    _json(args.out / "summary.json", report)


@torch.no_grad()
def run(args, contract, model, controls, score, *, training_keys=()):
    registration = read_pinned(args.checkpoint_review, args.checkpoint_review_sha256)
    if registration["scope"] == "validate sealed waveform guard":
        return review_waveform_conditions(args, registration, contract, model, controls, score)
    if registration["scope"] == "fit separate phrase mixtures by style":
        return review_style_conditions(args, registration, contract, model, controls, score, training_keys)
    endpoints = registration["endpoints"]
    fractions = registration["fractions"]
    names = [item["name"] for item in endpoints]
    phrase = "phrase_fit_sha256" in contract
    training_cases = registration.get("training_cases")
    scope = "reserved phrase optimizer validation" if phrase else "reserved optimizer validation"
    if training_cases is not None:
        scope = "fit phrase blend on registered training scripts"
        if (not phrase or not training_cases or len(training_cases) != len(set(training_cases))
                or not set(training_cases).issubset(training_keys)):
            raise ValueError("phrase fraction fitting requires distinct cases in the original training split")
    if (registration["scope"] != scope or not names or len(set(names)) != len(names)
            or not fractions or fractions != sorted(set(fractions)) or not 0 < fractions[0] <= fractions[-1] <= 1
            or (phrase and (len(endpoints) != 2 or fractions[-1] >= 1
                            or endpoints[0]["sha256"] == endpoints[1]["sha256"]))):
        raise ValueError("expected distinct completed endpoints and fixed increasing checkpoint fractions")
    if registration["parent_fit_sha256"] != contract["initial_fit_sha256"]:
        raise ValueError("interpolation must start at the parent of the registered endpoint fits")
    parent = controls(model)
    candidates = {"parent": parent}
    if phrase:
        arms, blends, progress = phrase_arms(*endpoints, fractions, contract, model, controls)
        candidates.update(blends)
    else:
        arms = []
        for item in endpoints:
            vectors, _ = endpoint_conditions(item, contract, model, controls, ("native_pitch_trajectories_sha256",))
            for fraction in fractions:
                arm = f"arm-{len(arms) + 1}"
                candidates[arm] = torch.lerp(parent, vectors, fraction)
                arms.append({"arm": arm, "endpoint": item["name"], "endpoint_sha256": item["sha256"],
                             "fraction": fraction})
    training = None
    if training_cases is not None:
        training = fit_phrase_fraction(training_cases, arms, candidates, score)
        if training["selection"] is None:
            _json(args.out / "summary.json", {**contract, "epochs": [], "review": [], "best": None,
                                            "review_source_sha256": sha256(Path(__file__)), "training": training})
            return
        choice = training["selection"]["arm"]
        arms = [arms[0], next(arm for arm in arms if arm["arm"] == choice), arms[-1]]
        candidates = {name: candidates[name] for name in ("parent", *(arm["arm"] for arm in arms))}
        scores = score(candidates, phase="phrase-blend-validation")
    else:
        scores = score(candidates)
    baseline = scores["parent"]
    if phrase:
        verify_phrase_controls(scores, arms, progress)
    for arm in arms:
        arm["metrics"] = scores[arm["arm"]]
        arm["admitted"] = (phrase_improves(arm["metrics"], baseline) if phrase
                           else qualifies(arm["metrics"], baseline))
    eligible = arms if training is None else arms[1:-1]
    selected = min((arm for arm in eligible if arm["admitted"]), key=lambda arm: arm["metrics"]["loss"], default=None)
    if selected is not None:
        path = args.out / "conditions.safetensors"
        _atomic(path, lambda file: file.write(save({"global_condition": candidates[selected["arm"]].cpu().contiguous()})))
        selected = {**selected, "condition_sha256": sha256(path)}
        _json(args.out / "best.json", selected)
    summary = {**contract, "baseline": baseline, "epochs": [], "review": arms,
               "review_source_sha256": sha256(Path(__file__)), "best": selected}
    if training is not None:
        summary["training"] = training
    _json(args.out / "summary.json", summary)
