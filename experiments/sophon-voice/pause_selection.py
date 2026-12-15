"""Route acoustic fitting through fold predictions and subsequent replay through a frozen forest."""

from pathlib import Path

import fit_pause_phase as phase
import numpy as np
from audit_opening_breath import digest, read_pinned
from fit_pause_context import evidence
from fit_pause_cursor import predict, tokenizer_for


def by_script(records, probabilities, threshold):
    if (
        probabilities.ndim != 1
        or not np.isfinite(probabilities).all()
        or not np.all((0 <= probabilities) & (probabilities <= 1))
    ):
        raise ValueError("Invalid fold probabilities")
    masks = {}
    start = 0
    for record in records:
        n = record["frames"]
        key = record["id"]
        if key in masks or n <= 0:
            raise ValueError("Invalid training schedule")
        masks[key] = probabilities[start : start + n] > threshold
        start += n
    if start != len(probabilities):
        raise ValueError("Different fold frame count")
    return masks


class PhaseDetector:
    def __init__(self, root, plan):
        origin = read_pinned(root / "phase-plan.json", plan["detector_plan"])
        fit = read_pinned(root / "phase/fit.json", plan["detector_fit"])
        phase.registered(origin)
        primary = origin["primary"]
        arm = fit["arms"][primary]
        forest = root / "phase" / (primary + ".npz")
        predictions = root / "phase/training.npz"
        source = Path(origin["source_dir"])
        stats = read_pinned(source / "stats.json", plan["stats"])
        if (
            fit["plan_sha256"] != plan["detector_plan"]
            or fit["code_sha256"] != digest(Path(phase.__file__))
            or plan["selector_sha256"] != digest(Path(__file__))
            or not fit["passes"]
            or not fit["opened_validation"]
            or any(not all(arm[k]["checks"].values()) for k in ("crossfit", "validation"))
            or any(
                origin[k] != plan[k]
                for k in ("source_plan", "summary", "capture", "tokenizer_sha256", "trees", "folds")
            )
            or digest(forest) != arm["weights"]
            or digest(predictions) != fit["predictions"]
            or plan["primary"] != "low"
            or plan["channels"] != {"low": 3, "wide": 8}
            or stats["groups"]["human"]["core"]["low"][1] != plan["level"]
        ):
            raise ValueError("Unqualified phase detector or different source")
        self.tokenizer = tokenizer_for(origin)
        self.threshold = arm["threshold"]
        with np.load(forest, allow_pickle=False) as f:
            self.state = dict(f)
        with np.load(predictions, allow_pickle=False) as f:
            self.training = by_script(evidence(plan, "train"), f[primary], self.threshold)
        if sum(int(v.sum()) for v in self.training.values()) != arm["crossfit"]["active"]:
            raise ValueError("Different training selections")
        self.expected = arm

    def select(self, clip, row, *, training=False, verify=False):
        if training:
            return self.training[row["id"]]
        if row["id"] in self.training:
            raise ValueError("Training scripts must use out-of-fold scores")
        ends = clip["windows"][:, 1]

        def compute(n, schedule):
            return phase.features(clip["mel"][:, :n], clip["features"][:, :n], schedule, row, self.tokenizer)

        full = compute(clip["mel"].shape[1], ends)
        if verify:
            for i, n in enumerate(ends):
                if not np.array_equal(compute(n, ends[: i + 1]), full[:n]):
                    raise ValueError("Future acoustic data required")
        return predict(self.state, full) > self.threshold
