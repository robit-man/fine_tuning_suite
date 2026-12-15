"""Rebuild out-of-fold pause decisions and localize missed noise and protected speech."""

from argparse import ArgumentParser
from pathlib import Path

import fit_pause_support as support
import fit_pause_window as window
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy, read_clip
from fit_pause_context import evidence
from fit_pause_cursor import tokenizer_for


def distance(mask):
    """Absolute distance to the nearest true frame, in frames. No wrap between scripts."""
    pos = np.arange(len(mask))
    previous = np.maximum.accumulate(np.where(mask, pos, -len(mask)))
    following = np.minimum.accumulate(np.where(mask, pos, 2 * len(mask))[::-1])[::-1]
    return np.minimum(np.minimum(pos - previous, following - pos), len(mask))


def clocks(clip, wave):
    n = len(wave) // 480
    labels = clip["labels"].reshape(-1, 2)
    speech = (labels == "speech").any(1)
    gap = (labels == "gap").all(1)
    ids = np.arange(n)
    room = window.first_access(n, clip["windows"][:, 1]) - ids
    power = energy(wave)
    return {
        "room": room,
        "distance": distance(speech),
        "gap_distance": distance(gap),
        "low": power["low"],
        "band": power["speech_band"],
        "high": power["high"],
        "hz": power["peak_hz"],
        "pitch": clip["pitch"],
        "position": ids,
    }


def breakdown(x, selected):
    def bucket(group):
        target = group & x["target"]
        return {
            "frames": int(group.sum()),
            "target": int(target.sum()),
            "hit": int((target & selected).sum()),
            "speech": int((group & x["speech"]).sum()),
            "speech_flags": int((group & selected & x["speech"]).sum()),
            "outside_flags": int((group & selected & ~x["gap"]).sum()),
        }

    groups = {}
    for name, key, bounds in (
        ("access", "room", [0, 1, 3, 7, 11]),
        ("word_distance", "distance", [0, 1, 2, 3, 5, 9]),
        ("low_dbfs", "low", [-60, -50, -45, -40, -35]),
        ("speech_dbfs", "band", [-60, -55, -50, -45, -40, -35]),
        ("frequency", "hz", [25, 50, 75, 100, 125]),
        ("pitch", "pitch", [0, 10, 50, 125]),
    ):
        index = np.digitize(x[key], bounds, right=True)
        groups[name] = {str(bound): bucket(index == i) for i, bound in enumerate([*bounds, "above"])}
    groups["family"] = {f: bucket(x["family"] == f) for f in np.unique(x["family"]).tolist()}
    sites = []
    for u in np.unique(x["utterance"]):
        script = x["utterance"] == u
        for site in np.unique(x["sites"][script & x["target"]]):
            mask = script & x["target"] & (x["sites"] == site)
            peak = np.flatnonzero(mask)[x["low"][mask].argmax()]
            sites.append(
                {
                    "id": str(x["key"][peak]),
                    "site": int(site),
                    "targets": int(mask.sum()),
                    "selected": int((mask & selected).sum()),
                    "max_dbfs": float(x["low"][peak]),
                    "peak_position": int(x["position"][peak]),
                    "peak_selected": bool(selected[peak]),
                }
            )
    flags = []
    for i in np.flatnonzero(selected & ~x["gap"]):
        flags.append(
            {
                "id": str(x["key"][i]),
                "position": int(x["position"][i]),
                "speech": bool(x["speech"][i]),
                **{k: float(x[k][i]) for k in ("low", "band", "high", "pitch", "hz", "gap_distance")},
            }
        )
    return {"groups": groups, "sites": sites, "outside": flags}


def run(args):
    src = args.source
    receipt = read_pinned(src / "support-ordered/fit.json", args.fit_sha256)
    plan = read_pinned(src / "support-ordered-plan.json", receipt["plan_sha256"])
    base = read_pinned(src / "ordered/fit.json", plan["parent"])
    if (
        receipt["code_sha256"] != digest(Path(support.__file__))
        or base["code_sha256"] != digest(Path(window.__file__))
        or plan["kind"] != "pause_support_v1"
        or plan["folds"] != 4
        or plan["primary"] != "joint"
    ):
        raise ValueError("Changed source or training comparison")
    args.out.mkdir(mode=0o700)
    blocks, masks = window.matrix(plan, "train", tokenizer_for(plan))
    scores = {}
    for i, name in enumerate(("target", "gap")):
        scores[name], pin = window.fit_export(plan, blocks["available"], masks, masks[name], args.out, name, i * 5)
        if pin != receipt["weights"][name]:
            raise ValueError("Prior classifier did not reproduce")
    all_scores = {**support.combine(**scores), "target": scores["target"]}
    earlier = {**receipt["arms"], "target": base["arms"]["available"]}
    records = evidence(plan, "train")
    pieces = []
    for row in records:
        clip, wave = read_clip(Path(plan["capture"]), row)
        piece = clocks(clip, wave)
        key = row["id"]
        pieces.append(
            {**piece, "key": np.repeat(key, row["frames"]), "family": np.repeat(key.split("-")[-2], row["frames"])}
        )
    x = {**masks, **{k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}}
    if not np.array_equal(np.unique(x["key"], return_inverse=True)[1], x["utterance"]):
        raise ValueError("Fold order changed")
    arms = {}
    for name, pred in all_scores.items():
        prior = earlier[name]
        threshold = window.calibrate(pred, masks)
        if threshold != prior["threshold"] or window.assess(pred, threshold, masks) != prior["crossfit"]:
            raise ValueError("Different decision counts or threshold")
        arms[name] = breakdown(x, pred > threshold)
    cache = args.out / "diagnostic.npz"
    np.savez_compressed(cache, **x, **{name + "_score": arr for name, arr in all_scores.items()})
    write_json(
        args.out / "audit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "fit_sha256": args.fit_sha256,
            "data_sha256": digest(cache),
            "arms": arms,
            "scope": "Training scripts only. Upper bounds are inclusive.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fit-sha256", required=True)
    run(cli.parse_args())
