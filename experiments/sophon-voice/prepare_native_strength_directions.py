"""Match the magnitude of two fitted Talker directions for an isolated render comparison."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json


def conditions(path, checksum):
    fit = read_pinned(path, checksum)
    artifact = path.with_name("conditions.safetensors")
    if digest(artifact) != fit["best"]["condition_sha256"]:
        raise ValueError(f"Condition weights changed for {path}")
    array = load_file(artifact)["global_condition"]
    if array.ndim != 2 or len(array) != len(fit["styles"]) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite fitted style vectors in {path}")
    return fit, array.astype(np.float64)


def match_norm(source, anchor):
    if source.shape != anchor.shape or source.ndim != 2:
        raise ValueError("Direction controls require the same style vectors and hidden width")
    old_norm = np.linalg.norm(source, axis=1)
    target_norm = np.linalg.norm(anchor, axis=1)
    if not np.all(np.isfinite(old_norm) & np.isfinite(target_norm) & (old_norm > 0) & (target_norm > 0)):
        raise ValueError("Direction controls require positive finite magnitudes")
    matched = (source * (target_norm / old_norm)[:, None]).astype(np.float32)
    achieved_norm = np.linalg.norm(matched.astype(np.float64), axis=1)
    if not np.allclose(achieved_norm, target_norm, atol=1e-7, rtol=1e-6):
        raise ValueError("The generated condition did not match the reference magnitude")
    return matched, old_norm, target_norm, achieved_norm


def prepare(args):
    original, shared = conditions(args.shared, args.shared_sha256)
    lexical, retained = conditions(args.lexical, args.lexical_sha256)
    closed = read_pinned(args.calibration, args.calibration_sha256)
    identity = ("styles", "audit_sha256", "voice_sha256")
    if any(original[field] != lexical[field] for field in identity):
        raise ValueError("Fitted conditions came from different Talkers, speakers or style orders")
    if (closed["sources"]["fit"]["sha256"] != args.shared_sha256 or closed["panels"].keys() != set(original["styles"])
            or sum(len(panel["cases"]) for panel in closed["panels"].values()) != 24):
        raise ValueError("The direction comparison must reuse the complete 24-script training calibration panel")
    vectors, original_norm, lexical_norm, matched_norm = match_norm(shared, retained)
    cosine = np.sum((shared / original_norm[:, None]) * (retained / lexical_norm[:, None]), axis=1)
    args.out.mkdir(mode=0o700)
    output = args.out / "shared-matched"
    output.mkdir(mode=0o700)
    artifact = output / "conditions.safetensors"
    save_file({"global_condition": vectors}, artifact)
    summary_path = output / "summary.json"
    write_json(summary_path, {**{field: original[field] for field in identity},
                              "scope": "Magnitude-matched control derived from the shared Talker direction",
                              "source_summary_sha256": args.shared_sha256,
                              "magnitude_anchor_summary_sha256": args.lexical_sha256,
                              "best": {"condition_sha256": digest(artifact)}})
    data = {"scope": "Paired original Talker direction screen on the registered training calibration scripts",
            "calibration_sha256": args.calibration_sha256, "seed": closed["seed"], "panels": closed["panels"],
            "native_audit": closed["sources"]["native_audit"], "strengths": ["50", "100", "150"],
            "original_summary_sha256": args.shared_sha256,
            "conditions": {"shared-matched": {"path": str(summary_path.resolve()), "sha256": digest(summary_path)},
                           "lexical": {"path": str(args.lexical.resolve()), "sha256": args.lexical_sha256}},
            "magnitudes": {style: {"original": float(original_norm[index]), "lexical": float(lexical_norm[index]),
                                   "shared_matched": float(matched_norm[index]), "direction_cosine": float(cosine[index])}
                           for index, style in enumerate(original["styles"])}}
    write_json(args.out / "registration.json", data)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("shared", "lexical", "calibration"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    prepare(parser.parse_args())
