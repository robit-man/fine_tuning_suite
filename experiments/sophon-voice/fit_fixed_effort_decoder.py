"""Learn a causal, gain-preserving mel residual from matched fitting speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import math
import os
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_mel_effort import native_mel
from fit_waveform_vocal_effort import decode
from prepare_talker_word_alignment import anchors_on_reference


BANDS = 80
KNOTS = 16
HOP_S = .020
RIDGE = .20
MAX_CHANGE = .45  # Natural log magnitude, approximately 3.9 dB per coarse band.
MIN_POSTERIOR = .70


def centered_knots(mel):
    knots = F.avg_pool1d(mel.T[:, None], BANDS // KNOTS).squeeze(1)
    return knots - knots.mean(-1, keepdim=True)


def design(mel, center, scale):
    inputs = ((centered_knots(mel) - center) / scale).clamp(-4., 4.)
    return torch.cat((torch.ones_like(inputs[:, :1]), inputs), dim=-1)


def predict(mel, weights):
    center, scale, coefficients = (weights[key].to(mel) for key in ("center", "scale", "coefficients"))
    return (design(mel, center, scale) @ coefficients).clamp(-MAX_CHANGE, MAX_CHANGE)


def transform(mel, weights, strength):
    if not math.isfinite(strength) or not 0 <= strength <= 1.5:
        raise ValueError("Use a registered finite strength from zero to 150 percent")
    if strength == 0 or mel.shape[-1] == 0:
        return mel
    values = mel.float()
    coarse = predict(values, weights)
    residual = F.interpolate(coarse[:, None], size=BANDS, mode="linear", align_corners=False).squeeze(1).T
    floor = weights["activity_floor"].to(values)
    activity = ((values.amax(dim=0) - floor) / 1.5).clamp(0., 1.)
    changed = values + strength * activity * residual
    # Equalize power independently on each mel frame. No rate, pitch or PCM gain actuator is applied.
    offset = ((2. * values).logsumexp(0) - (2. * changed).logsumexp(0)) / 2.
    return (changed + offset).to(mel)


def word_spans(reference, recording):
    return {index: span for index, span in anchors_on_reference(reference, recording).items()
            if span["posterior_mean"] >= MIN_POSTERIOR and span["end_s"] - span["start_s"] >= 2 * HOP_S}


def sample(mel, times):
    locations = (times / HOP_S - .5).clamp(0, mel.shape[-1] - 1)
    left, right = locations.floor().long(), locations.ceil().long()
    return torch.lerp(mel[:, left], mel[:, right], (locations - left).float())


def same_words(native, neutral, directed, reference, clocks):
    spans = [word_spans(reference, clock) for clock in clocks]
    shared = sorted(set.intersection(*(set(row) for row in spans)))
    times = (torch.arange(native.shape[-1], dtype=torch.float64) + .5) * HOP_S
    control, targets = [], []
    used = 0
    for index in shared:
        start, end = (spans[0][index][key] for key in ("start_s", "end_s"))
        valid = (times - HOP_S / 2 >= start) & (times + HOP_S / 2 <= end)
        if not valid.any():
            continue
        progress = (times[valid] - start) / (end - start)
        human = []
        for mel, clock in zip((neutral, directed), spans[1:], strict=True):
            left, right = (clock[index][key] for key in ("start_s", "end_s"))
            human.append(centered_knots(sample(mel, left + progress * (right - left))))
        control.append(native[:, valid])
        targets.append(human[1] - human[0])
        used += 1
    if not control:
        return None, None, 0
    return torch.cat(control, dim=1), torch.cat(targets), used


def ridge(rows, contextual):
    count = Counter(row["actor"] for row in rows)
    x = torch.cat([centered_knots(row["mel"]) for row in rows]).double()
    y = torch.cat([row["target"] for row in rows]).double().clamp(-MAX_CHANGE, MAX_CHANGE)
    w = torch.cat([torch.full((row["target"].shape[0],), 1. / (count[row["actor"]] * len(row["target"])), dtype=torch.float64)
                   for row in rows])
    w /= w.sum()
    center = w @ x
    scale = (w @ (x - center).square()).sqrt().clamp_min(.20)
    standardized = ((x - center) / scale).clamp(-4., 4.)
    inputs = torch.cat((torch.ones_like(standardized[:, :1]), standardized), dim=-1)
    weighted = inputs.T * w
    penalty = torch.eye(inputs.shape[1], dtype=inputs.dtype) * RIDGE
    penalty[0, 0] = 0
    coefficients = torch.linalg.solve(weighted @ inputs + penalty, weighted @ y)
    if not contextual:
        coefficients[0] = w @ y
        coefficients[1:] = 0
    floor = torch.cat([row["mel"].amax(dim=0) for row in rows]).quantile(.05) - 1.5
    return {"center": center.float(), "scale": scale.float(), "coefficients": coefficients.float(), "activity_floor": floor}


def errors(rows, weights=None):
    values = []
    for row in rows:
        target, mel = row["target"], row["mel"]
        observed = centered_knots(transform(mel, weights, 1.)) - centered_knots(mel) if weights else 0.
        values.append(float((observed - target).abs().mean()))
    return sum(values) / len(values)


def fit(rows, solve=ridge):
    folds = {}
    for actor in sorted({row["actor"] for row in rows}):
        training = [row for row in rows if row["actor"] != actor]
        validation = [row for row in rows if row["actor"] == actor]
        if not training or {row["script_sha256"] for row in training} & {row["script_sha256"] for row in validation}:
            raise ValueError("Each receiver fold must omit its readers and transcript groups")
        folds[actor] = {"fit_pairs": len(training), "omitted_pairs": len(validation), "neutral": errors(validation),
                        "constant": errors(validation, solve(training, False)),
                        "contextual": errors(validation, solve(training, True))}
    methods = [name for name in ("constant", "contextual")
               if all(fold[name] < fold["neutral"] for fold in folds.values())]
    selected = min(methods, key=lambda name: sum(fold[name] for fold in folds.values()), default=None)
    return folds, selected, solve(rows, selected == "contextual") if selected else None


def run(args, *, pair_targets=same_words, fit_style=fit, alignment="relative-word", residual="full-band"):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use explicit CPU scope for fixed decoder fitting")
    torch.set_num_threads(2)
    registered = read_pinned(args.source / "registration.json", args.registration_sha256)
    review = read_pinned(args.source / "ctc-input.json", registered["ctc_input_sha256"])["review"]
    summary = read_pinned(args.ctc, args.ctc_sha256)
    if (summary["input_sha256"] != registered["ctc_input_sha256"] or summary["aligner_sha256"] != args.aligner_sha256
            or summary["device"] != "cpu"):
        raise ValueError("Use the exact registered fitting audio on the pinned CPU word clock")
    catalog = {row["parent"]: row for row in review}
    clocks = {row["parent"]: row for row in summary["rows"]}
    if clocks.keys() != catalog.keys() or len(clocks) != len(review) or len(summary["rows"]) != len(review):
        raise ValueError("The aligner must account for every registered audio file")
    if any(row["playback"]["sha256"] != clocks[key]["hash"] for key, row in catalog.items()):
        raise ValueError("A source alignment used a different waveform")
    mels = read_pinned(args.anchors / "mels/summary.json", registered["mel_summary_sha256"])
    if mels["fit_evidence_sha256"] != registered["fit_evidence_sha256"]:
        raise ValueError("Native mels belong to another fitting receipt")
    anchors = {row["id"]: row for row in mels["rows"]}

    @lru_cache(maxsize=None)
    def stock(key):
        row = anchors[key]
        path = args.anchors / "mels" / f"{key}.npy"
        if digest(path) != row["mel_sha256"]:
            raise ValueError("An original native decoder mel changed")
        mel = torch.from_numpy(np.load(path, allow_pickle=False)).float()
        if list(mel.shape) != row["mel_shape"] or not torch.isfinite(mel).all():
            raise ValueError("Original native decoder mel geometry changed")
        return mel

    @lru_cache(maxsize=None)
    def human(key):
        audio = catalog[key]["playback"]
        data = Path(audio["file"]).read_bytes()
        if sha256(data).hexdigest() != audio["sha256"]:
            raise ValueError("An original human fitting recording changed")
        return native_mel(decode(data))

    groups, admission = defaultdict(list), []
    for number, row in enumerate(registered["pairs"], 1):
        roles = [row[key] for key in ("native", "neutral", "directed")]
        reference = words(catalog[roles[0]]["annotation"])
        mel, target, count = pair_targets(stock(row["anchor"]), human(roles[1]), human(roles[2]),
                                          reference, [clocks[key] for key in roles])
        admission.append({"id": row["id"], "words": len(reference), "matched_words": count,
                          "matched_frames": 0 if mel is None else mel.shape[-1]})
        if count:
            groups[row["style"]].append({**row, "mel": mel, "target": target})
        print(f"Fixed affect fitting pairs {number}/{len(registered['pairs'])}", flush=True)
    args.out.mkdir(mode=0o700)
    scores, parameters = {}, {}
    for style in registered["styles"]:
        rows = groups[style]
        if {row["actor"] for row in rows} != set(registered["voices"]):
            scores[style] = {"selected": None, "reason": "insufficient matched speech across readers", "matched_pairs": len(rows)}
            continue
        folds, selected, weights = fit_style(rows)
        scores[style] = {"selected": selected, "folds": folds, "matched_pairs": len(rows)}
        if weights:
            for name, tensor in weights.items():
                parameters[f"{style}.{name}"] = tensor.contiguous()
    output = args.out / "control.safetensors"
    if parameters:
        save_file(parameters, output)
    write_json(args.out / "fit.json", {"registration_sha256": args.registration_sha256, "alignment": alignment, "residual": residual,
                                       "ctc_sha256": args.ctc_sha256, "styles": scores, "admission": admission,
                                       "selected_styles": [style for style, score in scores.items() if score["selected"]],
                                       "checkpoint_sha256": digest(output) if parameters else None})


def arguments(description=__doc__):
    parser = ArgumentParser(description=description)
    for name in ("source", "ctc", "anchors", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "ctc", "aligner"):
        parser.add_argument(f"--{name}-sha256", required=True)
    return parser


if __name__ == "__main__":
    run(arguments().parse_args())
