"""Fit causal native word boundaries to the release scorer's training-only timing."""

from argparse import ArgumentParser
from difflib import SequenceMatcher
from functools import lru_cache
import re
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json


LEXICAL = re.compile(r"[a-z]+(?:['’][a-z]+)*", re.IGNORECASE)


def matched_words(reference, scored):
    expected = list(LEXICAL.finditer(reference))
    observed = [(token.group(), word["start_s"], word["end_s"]) for word in scored["words"] for token in LEXICAL.finditer(word["word"])]
    left = [match.group().casefold().replace("’", "'") for match in expected]
    right = [item[0].casefold().replace("’", "'") for item in observed]
    blocks = SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
    matched = {}
    for block in blocks:
        if block.size < 2 and len(left) != 1:
            continue
        for offset in range(block.size):
            start, stop = observed[block.b + offset][1:]
            if 0 <= start < stop <= scored["audio_seconds"]:
                matched[block.a + offset] = (start, stop)
    return expected, matched


def timing_features(text, raw, char_span, tick, cursors, frames):
    """Read text and only native acoustic frames strictly before the target cursor."""
    left, right = char_span
    before, target = text[:left], text[left:right]
    numeric = [*raw, len(list(LEXICAL.finditer(before))), len(list(LEXICAL.finditer(target))),
               float(bool(before.rstrip() and before.rstrip()[-1] in ".,;:!?")),
               float(bool(target.rstrip() and target.rstrip()[-1] in ".,;:!?")),
               tick / max(1, cursors[tick]), len(set(cursors[max(0, tick - 20):tick]))]
    zero = np.zeros(frames.shape[-1], dtype=np.float32)
    last = frames[tick - 1] if tick else zero
    delta = last - frames[tick - 2] if tick > 1 else zero
    return numeric, np.concatenate([value / max(np.linalg.norm(value), 1e-6) for value in (last, delta)])


def native_seconds(tick):
    return .04 * (4 * tick - (4 * tick) // 26)


@lru_cache(maxsize=128)
def read_frames(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Native timing capture changed at {path}")
    return load_file(path)["frames"].float().numpy()


def entries(args, broad, marked, split, recognition):
    stock = read_pinned(args.ordinary / "summary.json", broad["capture_sha256"])
    ordinary = {row["id"]: row for row in stock["rows"]}
    observed = {(row["role"], row["id"]): row for row in recognition["rows"]}
    if len(observed) != len(recognition["rows"]):
        raise ValueError("Duplicate training waveform in recognition")
    held_ordinary = set(broad["check_scripts"])
    held_marked = set(split["optimizer_check_scripts"])
    train_ordinary = {row["script"] for row in broad["word_rows"]} - held_ordinary
    train_marked = {row["script_sha256"] for row in marked["rows"]} - held_marked
    if (held_marked & train_ordinary) or (held_ordinary & train_marked):
        raise ValueError("A timing script crosses the fit and optimizer-check boundary")

    for row in broad["word_rows"]:
        name, word = row["reference"], row["ordinal"]
        source, score = ordinary[name], observed["ordinary", name]
        if row["waveform_sha256"] != score["waveform_sha256"] or source["waveform_sha256"] != score["waveform_sha256"]:
            raise ValueError(f"Clock references different ordinary PCM for {name}")
        text = source["tagged_text"].strip()
        expected, match = matched_words(text, score)
        if word not in match:
            continue
        cursors = source["text_alignment"]["pre_step_cursors"]
        tick = next(index for index in range(len(cursors)) if abs(native_seconds(index) - row["start_cursor_s"]) < 1e-6)
        frames = read_frames(args.ordinary / f"{name}.safetensors", source["latent_sha256"])
        features, prefix = timing_features(text, row["features"], expected[word].span(), tick, cursors, frames)
        yield ("ordinary", name, row["script"] in held_ordinary, row["start_cursor_s"], row["end_cursor_s"],
               row["observed_s"], match[word], features, prefix)

    for row in marked["rows"]:
        name = row["directed"]
        score = observed["marked", name]
        if row["waveform_sha256"] != score["waveform_sha256"]:
            raise ValueError(f"Clock references different marked PCM for {name}")
        before, rest = row["tagged_text"].split("<strong>", 1)
        phrase, after = rest.split("</strong>", 1)
        text = before + phrase + after
        span = len(before), len(before) + len(phrase)
        expected, match = matched_words(text, score)
        selected = [i for i, word in enumerate(expected) if word.end() > span[0] and word.start() < span[1]]
        if not selected or not all(i in match for i in selected):
            continue
        cursors = row["text_alignment"]["pre_step_cursors"]
        tick = next(index for index, cursor in enumerate(cursors) if cursor in row["marked_tokens"])
        entry, exit_time = [value * .02 for value in row["mel_range"]]
        if abs(native_seconds(tick) - entry) > 1e-6:
            raise ValueError(f"Marked cursor differs from the registered native sample clock for {name}")
        recent = cursors[max(0, tick - 10):tick]
        seed = [len(row["marked_tokens"]), len(phrase), len(recent) / max(1, len(set(recent))), np.log1p(tick), int(tick == 0)]
        frames = read_frames((args.marked_root / name).with_suffix(".safetensors"), row["latent_sha256"])
        features, prefix = timing_features(text, seed, span, tick, cursors, frames)
        yield ("marked", name, row["script_sha256"] in held_marked, entry, exit_time, row["word_seconds"],
               (match[selected[0]][0], match[selected[-1]][1]), features, prefix)


def metrics(actual, expected):
    difference = 1000 * (actual - expected)
    return {"words": len(expected), "median_onset_error_ms": float(np.median(np.abs(difference[:, 0]))),
            "median_offset_error_ms": float(np.median(np.abs(difference[:, 1]))),
            "median_signed_onset_ms": float(np.median(difference[:, 0])),
            "median_signed_offset_ms": float(np.median(difference[:, 1])),
            "both_within_120_ms": int((np.abs(difference).max(axis=1) <= 120).sum())}


def fit(args):
    recognition = read_pinned(args.recognition, args.recognition_sha256)
    broad = read_pinned(args.broad_clocks, recognition["broad_clock_sha256"])
    marked = read_pinned(args.marked_clocks, recognition["marked_clock_sha256"])
    split = read_pinned(args.split, args.split_sha256)
    if split["clocks_sha256"] != recognition["marked_clock_sha256"]:
        raise ValueError("Whisper clock fit must use the pinned script split")
    registered = list(entries(args, broad, marked, split, recognition))
    roles, _, checks, onset, end, ctc_targets, whisper_targets, numeric, prefixes = zip(*registered)
    held = np.asarray(checks)
    marker = np.asarray(roles) == "marked"
    train = ~held
    if not all((subset & part).any() for subset in (held, train) for part in (marker, ~marker)):
        raise ValueError("Each role needs separate fitting and script checks")
    numeric, targets, ctc = np.asarray(numeric), np.asarray(whisper_targets), np.asarray(ctc_targets)
    entry = np.asarray(onset)[:, None]
    center, scale = numeric[train].mean(axis=0), np.maximum(numeric[train].std(axis=0), 1e-6)
    values = (numeric - center) / scale
    design = np.column_stack((np.ones(len(roles)), marker, values / np.sqrt(values.shape[1])))
    design_prefix = np.column_stack((design, np.asarray(prefixes)))
    sample_weight = np.sqrt(np.where(marker[train], (train & ~marker).sum() / (train & marker).sum(), 1.))

    def estimate(features):
        weighted = features[train] * sample_weight[:, None]
        beta = weighted.T @ np.linalg.solve(weighted @ weighted.T + 4 * np.eye(len(weighted)),
                                             (targets - entry)[train] * sample_weight[:, None])
        return entry + features @ beta, beta

    text, text_weights = estimate(design)
    causal, causal_weights = estimate(design_prefix)
    prior = broad["predictor"]
    ctc_prediction = entry + np.asarray(prior["offsets"]) + (numeric[:, :5] - prior["feature_mean"]) / prior["feature_std"] @ prior["weights"]
    compare = {"native_cursor": np.column_stack((onset, end)), "prior_ctc_clock": ctc_prediction,
               "ctc_reference": ctc, "whisper_text": text, "whisper_text_and_prefix": causal}
    results = {model: {key: metrics(predict[held & cohort], targets[held & cohort]) for key, cohort in
                       (("ordinary", ~marker), ("marked", marker))} for model, predict in compare.items()}

    def rank(model):
        marked_check = results[model]["marked"]
        onset, offset = (marked_check[key] for key in ("median_onset_error_ms", "median_offset_error_ms"))
        return max(onset, offset), -marked_check["both_within_120_ms"], onset + offset

    selected = min(("whisper_text", "whisper_text_and_prefix"), key=rank)
    args.out.mkdir(mode=0o700)
    np.savez(args.out / "parameters.npz", center=center, scale=scale, text_weights=text_weights, prefix_weights=causal_weights)
    write_json(args.out / "summary.json", {"scope": "Whisper-aligned native timing fit, training and script-disjoint optimizer checks",
                                           "recognition_sha256": args.recognition_sha256, "split_sha256": args.split_sha256,
                                           "fit_source_sha256": digest(Path(__file__)), "weights_sha256": digest(args.out / "parameters.npz"),
                                           "registered": {"ordinary": len(broad["word_rows"]), "marked": len(marked["rows"])},
                                           "matched": {"ordinary": int((~marker).sum()), "marked": int(marker.sum())},
                                           "fit": {"ordinary": int((train & ~marker).sum()), "marked": int((train & marker).sum())},
                                           "selected": selected, "metrics": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("broad-clocks", "marked-clocks", "ordinary", "marked-root", "recognition", "split", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("recognition", "split"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
