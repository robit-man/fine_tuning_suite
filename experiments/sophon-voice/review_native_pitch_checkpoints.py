"""Select an admissible update size on the reserved native pitch optimizer cases."""

from pathlib import Path

from safetensors.torch import save
import torch

from audit_opening_breath import read_pinned
from hift_reference_oracle import sha256, verify
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json


CONTRACT_FIELDS = (
    "audit_sha256", "targets_sha256", "registration_sha256", "styles", "groups", "native_model_revision",
    "voice_sha256", "pitch_targets_sha256", "native_pitch_trajectories_sha256", "initial_fit_sha256",
    "native_lexical_replay_sha256",
)


def qualifies(candidate, parent):
    return (candidate["loss"] < parent["loss"] and candidate["pitch_mae_st"] < parent["pitch_mae_st"]
            and candidate["pitch_material_mae_st"] < parent["pitch_material_mae_st"]
            and candidate["pitch_near_mean_abs_shift_st"] <= parent["pitch_near_mean_abs_shift_st"])


def endpoint_vectors(item, contract, model, controls):
    path = Path(item["path"])
    verify(path, item["sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    endpoint = state["contract"]
    if any(endpoint[key] != contract[key] for key in CONTRACT_FIELDS):
        raise ValueError(f"endpoint does not share the frozen native optimizer contract: {item['name']}")
    progress = state["progress"]
    if progress["epoch"] != endpoint["epochs_planned"] or progress["step"] != 0 or not progress["history"]:
        raise ValueError(f"endpoint is not a completed optimizer epoch: {item['name']}")
    controls.load_state_dict(state["controls"], strict=True)
    vectors = controls(model)
    if not torch.isfinite(vectors).all():
        raise ValueError(f"endpoint contains nonfinite native conditions: {item['name']}")
    return vectors


@torch.no_grad()
def run(args, contract, model, controls, score):
    registration = read_pinned(args.checkpoint_review, args.checkpoint_review_sha256)
    endpoints = registration["endpoints"]
    fractions = registration["fractions"]
    names = [item["name"] for item in endpoints]
    if (registration["scope"] != "reserved optimizer validation" or not names or len(set(names)) != len(names)
            or not fractions or fractions != sorted(set(fractions)) or not 0 < fractions[0] <= fractions[-1] <= 1):
        raise ValueError("expected distinct completed endpoints and a fixed increasing grid between parent and endpoint")
    if registration["parent_fit_sha256"] != contract["initial_fit_sha256"]:
        raise ValueError("interpolation must start at the parent of the registered endpoint fits")
    parent = controls(model)
    candidates = {"parent": parent}
    arms = []
    for item in endpoints:
        vectors = endpoint_vectors(item, contract, model, controls)
        for fraction in fractions:
            arm = f"arm-{len(arms) + 1}"
            candidates[arm] = torch.lerp(parent, vectors, fraction)
            arms.append({"arm": arm, "endpoint": item["name"], "endpoint_sha256": item["sha256"],
                         "fraction": fraction})
    scores = score(candidates)
    baseline = scores["parent"]
    for arm in arms:
        arm["metrics"] = scores[arm["arm"]]
        arm["admitted"] = qualifies(arm["metrics"], baseline)
    selected = min((arm for arm in arms if arm["admitted"]), key=lambda arm: arm["metrics"]["loss"], default=None)
    if selected is not None:
        path = args.out / "conditions.safetensors"
        _atomic(path, lambda file: file.write(save({"global_condition": candidates[selected["arm"]].cpu().contiguous()})))
        selected = {**selected, "condition_sha256": sha256(path)}
        _json(args.out / "best.json", selected)
    _json(args.out / "summary.json", {**contract, "baseline": baseline, "epochs": [], "review": arms,
                                    "review_source_sha256": sha256(Path(__file__)), "best": selected})
