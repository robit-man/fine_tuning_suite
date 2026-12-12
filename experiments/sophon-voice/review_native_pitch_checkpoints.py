"""Review learned conditions on the reserved native optimizer cases."""

from math import isclose
from pathlib import Path

from safetensors.torch import save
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


@torch.no_grad()
def run(args, contract, model, controls, score):
    registration = read_pinned(args.checkpoint_review, args.checkpoint_review_sha256)
    endpoints = registration["endpoints"]
    fractions = registration["fractions"]
    names = [item["name"] for item in endpoints]
    phrase = "phrase_fit_sha256" in contract
    scope = "reserved phrase optimizer validation" if phrase else "reserved optimizer validation"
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
    scores = score(candidates)
    baseline = scores["parent"]
    if phrase:
        verify_phrase_controls(scores, arms, progress)
    for arm in arms:
        arm["metrics"] = scores[arm["arm"]]
        arm["admitted"] = (all(arm["metrics"][key] < baseline[key] for key in PHRASE_FIELDS) if phrase
                           else qualifies(arm["metrics"], baseline))
    selected = min((arm for arm in arms if arm["admitted"]), key=lambda arm: arm["metrics"]["loss"], default=None)
    if selected is not None:
        path = args.out / "conditions.safetensors"
        _atomic(path, lambda file: file.write(save({"global_condition": candidates[selected["arm"]].cpu().contiguous()})))
        selected = {**selected, "condition_sha256": sha256(path)}
        _json(args.out / "best.json", selected)
    _json(args.out / "summary.json", {**contract, "baseline": baseline, "epochs": [], "review": arms,
                                    "review_source_sha256": sha256(Path(__file__)), "best": selected})
