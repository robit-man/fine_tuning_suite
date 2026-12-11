"""Fit signed energy and pitch targets from archived human word contrasts."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json


AXES = ("relative_power_db", "relative_pitch_semitones")


def expression_features(text, marked, memory, frames, cursors):
    """Read text conditioning and frames available before the first marked frame."""
    entry = next(index for index, cursor in enumerate(cursors) if cursor in marked)
    recent = cursors[max(0, entry - 10):entry]
    first = marked[0]
    center = memory[marked].mean(axis=0)
    left = memory[max(0, first - 3):first].mean(axis=0) if first else center
    prefix = frames[entry - 1] if entry else np.zeros(frames.shape[-1])
    for_part = (center, center - left, prefix)
    embedding = np.concatenate([part / max(np.linalg.norm(part), 1e-6) for part in for_part])
    markup = text.split("<strong>", 1)[1].split("</strong>", 1)[0]
    numbers = [len(marked), len(markup), len(recent) / max(1, len(set(recent))), np.log1p(entry)]
    return numbers, embedding


def score(predicted, target):
    return {"rows": len(target), "mae": float(np.mean(np.abs(predicted - target))),
            "direction_matches": int((predicted * target > 0).sum())}


def fit_axis(design, targets, held, penalty):
    observed = np.isfinite(targets)
    train, check = observed & ~held, observed & held
    labels, response = targets[train], targets[check]
    center = float(np.median(labels))
    bounded = float(np.max(np.abs(labels)))
    features = design[train]
    dual = np.linalg.solve(features @ features.T + penalty * np.eye(len(labels)), labels - center)
    weights = features.T @ dual
    prediction = np.clip(center + design[check] @ weights, -bounded, bounded)
    constant = score(np.full_like(response, center), response)
    learned = score(prediction, response)
    select_context = learned["mae"] < constant["mae"]
    return {"fit_count": len(labels), "constant": constant, "learned": learned,
            "selector": "context" if select_context else "constant",
            "selected_bias": center, "fit_absolute_maximum": bounded}, weights if select_context else np.zeros_like(weights)


def fit(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    split = read_pinned(args.split, args.split_sha256)
    if split["clocks_sha256"] != args.labels_sha256:
        raise ValueError("axis target fit requires the registered local optimizer split")
    held_scripts = set(split["optimizer_check_scripts"])
    numbers, embeddings, targets, held = [], [], [], []
    for index, row in enumerate(labels["rows"], 1):
        path = args.receipt / f"{row['directed']}.safetensors"
        if digest(path) != row["latent_sha256"]:
            raise ValueError(f"registered native context changed for {row['directed']}")
        tensors = load_file(path)
        memory, frames = (tensors[name].float().numpy() for name in ("text_memory", "frames"))
        clock = row["text_alignment"]
        if len(memory) != len(clock["token_ids"]) or len(frames) != len(clock["pre_step_cursors"]):
            raise ValueError("native context and cursor tensors disagree")
        numeric, embedding = expression_features(row["tagged_text"], row["marked_tokens"], memory, frames,
                                                  clock["pre_step_cursors"])
        numbers.append(numeric)
        embeddings.append(embedding)
        held.append(row["script_sha256"] in held_scripts)
        contrasts = [(row["human_target"][key], row["stock_target"][key]) for key in AXES]
        targets.append([human - stock if human is not None and stock is not None else np.nan for human, stock in contrasts])
        print(f"progress {index}/{len(labels['rows'])} {row['directed']}", flush=True)

    numbers, held = np.asarray(numbers), np.asarray(held)
    center = numbers[~held].mean(axis=0)
    scale = np.maximum(numbers[~held].std(axis=0), 1e-6)
    design = np.column_stack([(numbers - center) / scale / np.sqrt(numbers.shape[1]), np.asarray(embeddings)])
    targets = np.asarray(targets)
    penalty = 4.
    results, weights = {}, {}
    for index, key in enumerate(AXES):
        results[key], weights[key] = fit_axis(design, targets[:, index], held, penalty)
    args.out.mkdir(mode=0o700)
    np.savez(args.out / "weights.npz", center=center, scale=scale, **weights)
    write_json(args.out / "summary.json", {"scope": "Signed acoustic targets on script-disjoint optimizer checks",
                                           "labels_sha256": args.labels_sha256, "split_sha256": args.split_sha256,
                                           "source_sha256": digest(Path(__file__)), "ridge_penalty": penalty,
                                           "weight_sha256": digest(args.out / "weights.npz"), "axes": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("labels", "split", "receipt", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("labels-sha256", "split-sha256"):
        parser.add_argument(f"--{name}", required=True)
    fit(parser.parse_args())
