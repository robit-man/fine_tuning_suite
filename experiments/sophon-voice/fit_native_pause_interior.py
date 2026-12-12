"""Fit pause decisions at sustained quiet centers on the frozen training split."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import HOP, NONPAUSE_LIMIT, PROTECTED_LIMIT, RATE, inventory, limit_threshold, summarize
from native_pause_support import (
    ACOUSTIC_PCA_RANK, LEXICAL_FEATURES, NATIVE_FEATURES, TOKEN_OFFSETS, bound_clocks, case_features,
    native_context, previous_frame_projection, projected_acoustic_context, quiet_positions, temporal_context,
)
from probe_native_cadence_pcm import packet_boundaries
from qualify_native_pause_support import fit_receipt
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.data import transcript_digest


QUIET_WINDOWS_MS = (10, 30, 50, 70)
SPAN_FEATURES = ("duration_s", "mean_rms_db", "rms_range_db", "peak_range_db")


def centered_quiet(quiet, ends, edges, width):
    """Require the entire symmetric PCM window to be quiet and in the ready packet."""
    result = np.zeros(len(quiet), dtype=bool)
    if len(quiet) < width:
        return result
    radius = width // 2
    centers = np.arange(radius, len(quiet) - radius)
    both_sides = np.lib.stride_tricks.sliding_window_view(quiet, width).all(axis=1)
    packet = np.searchsorted(edges, ends[centers], side="left")
    result[centers] = both_sides & (ends[centers] - (radius + 1) * HOP >= edges[packet - 1]) & (
        ends[centers] + radius * HOP <= edges[packet]
    )
    return result


def first_centers(eligible, quiet, parents):
    """Consider the first center meeting the physical requirements in each quiet run."""
    if not len(eligible):
        return np.empty(0, dtype=int)
    begins = np.r_[True, parents[1:] != parents[:-1]]
    runs = np.cumsum(~quiet | begins)
    candidates = np.flatnonzero(eligible)
    _, first = np.unique(runs[candidates], return_index=True)
    return candidates[first]


def first_packet_groups(eligible, quiet, parents, packets):
    """Keep only the first eligible packet in each continuous quiet run."""
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        return []
    starts = np.r_[True, parents[1:] != parents[:-1]]
    runs = np.cumsum(~quiet | starts)[candidates]
    groups = np.split(candidates, np.flatnonzero(np.diff(runs)) + 1)
    return [group[packets[group] == packets[group[0]]] for group in groups]


def buffered_centers(groups, rms):
    """Choose deeper positions from the first eligible packet of each quiet run."""
    midpoint, quietest = [], []
    for inside in groups:
        center = (inside[0] + inside[-1]) / 2
        midpoint.append(inside[np.argmin(np.abs(inside - center))])
        quietest.append(inside[np.lexsort((np.abs(inside - center), rms[inside]))[0]])
    return {"midpoint": np.asarray(midpoint, dtype=int), "quietest": np.asarray(quietest, dtype=int)}


def span_triggers(scores, groups, threshold):
    accepted = [np.isfinite(scores[inside]) & (scores[inside] >= threshold) for inside in groups]
    return {
        "any_frame": np.asarray([mask.any() for mask in accepted], dtype=bool),
        "two_adjacent_frames": np.asarray([np.any(mask[:-1] & mask[1:] & (np.diff(inside) == 1))
                                           for mask, inside in zip(accepted, groups, strict=True)], dtype=bool),
    }


def span_acoustics(groups, base):
    """Measure only the guarded positions already available in the first packet."""
    return np.asarray([(len(inside) * HOP / RATE, np.mean(base[inside, 0]), np.ptp(base[inside, 0]),
                        np.ptp(base[inside, 1])) for inside in groups]).reshape(-1, len(SPAN_FEATURES))


def fit_model(base, acoustic, labels, index, primary_count=None, supplemental_share=None):
    pca = PCA(n_components=ACOUSTIC_PCA_RANK, svd_solver="full").fit(np.unique(acoustic[index], axis=0))
    features = np.column_stack((base[index], pca.transform(acoustic[index])))
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(class_weight="balanced", max_iter=500)
    weights = None
    if supplemental_share is not None:
        original = index < primary_count
        original_count = np.count_nonzero(original)
        extra_count = len(index) - original_count
        if not original_count or not extra_count:
            raise ValueError("Corpus weighting requires both sources in every fitting fold")
        weights = np.where(original, (1 - supplemental_share) * len(index) / original_count,
                           supplemental_share * len(index) / extra_count)
    model.fit(scaler.transform(features), labels[index] == "gap", sample_weight=weights)
    return pca, scaler, model


def predict(base, acoustic, pca, scaler, model):
    features = np.column_stack((base, pca.transform(acoustic)))
    return model.decision_function(scaler.transform(features))


def supplemental_clocks(args, primary_registration):
    evidence = read_pinned(args.supplemental, args.supplemental_sha256)
    paths = {name: Path(row["path"]) for name, row in evidence.items()}
    receipts = {name: read_pinned(paths[name], pin["sha256"]) for name, pin in evidence.items()}
    registration, audit, capture, source, ctc, whisper = (
        receipts[name] for name in ("registration", "compatibility", "capture", "source", "ctc", "whisper")
    )
    primary_ctc = read_pinned(args.ctc, args.ctc_sha256)
    primary_asr = read_pinned(args.whisper, args.whisper_sha256)
    primary_source = read_pinned(args.stock.with_name("source.json"), args.source_sha256)
    if (not audit["compatible"] or audit["matches"] != audit["cases"]
            or audit["trace_summary_sha256"] != evidence["capture"]["sha256"]
            or audit["trace_source_sha256"] != evidence["source"]["sha256"]
            or registration["capture_sha256"] != audit["stock_sha256"]
            or source["voice_sha256"] != args.voice_sha256 or whisper["voice_sha256"] != args.voice_sha256
            or not source["advance_trace"] or source["training_arm"] != "stock" or source["overlay_sha256"] is not None
            or source["audit_sha256"] != primary_source["audit_sha256"]
            or source["sample_rate_hz"] != RATE or ctc["aligner_sha256"] != primary_ctc["aligner_sha256"]
            or whisper["asr_sha256"] != primary_asr["asr_sha256"] or whisper["compute_type"] != primary_asr["compute_type"]):
        raise ValueError("Supplemental captures must match the original Talker, voice and verified timebases")
    stock = {row["id"]: row for row in capture["rows"]}
    asr = {row["id"]: row for row in whisper["rows"] if row["role"] == "ordinary"}
    align = {row["parent"]: row for row in ctc["rows"]}
    if (len(stock) != capture["completed"] or len(stock) != capture["replay_exact"]
            or stock.keys() != align.keys() or stock.keys() != asr.keys()):
        raise ValueError("Supplemental receipts need complete matching audio and two-clock inventories")
    reserved_scripts = {row["text_sha256"] for row in primary_registration["cases"].values()}
    reviewed = []
    for key, (split, script) in inventory(registration).items():
        if split != "train":
            continue
        row = stock[key]
        text = MARKUP.sub("", row["tagged_text"])
        wav = paths["capture"].parent / f"{key}.wav"
        if (transcript_digest(text) != script or script in reserved_scripts or key in primary_registration["cases"]
                or row["language"] != "en" or not row["native_replay_exact"]
                or digest(wav) != row["waveform_sha256"] or align[key]["hash"] != row["waveform_sha256"]
                or asr[key]["waveform_sha256"] != row["waveform_sha256"] or not asr[key]["words"]):
            raise ValueError(f"Invalid or overlapping supplemental training capture: {key}")
        reviewed.append({"parent": key, "annotation": text, "playback": {"file": str(wav)}})
        asr[key] = {**asr[key], "status": "scored"}
    if not reviewed:
        raise ValueError("No registered supplemental training scripts")
    return stock, reviewed, asr, align, paths["capture"].parent


def trajectory_rows(stock, reviewed, asr, align, folder, tokenizer, total, offset=0):
    projection = previous_frame_projection(next(iter(stock.values()))["latent_shape"][-1])
    parts = []
    for done, row in enumerate(reviewed, offset + 1):
        key = row["parent"]
        if asr[key]["status"] != "scored":
            raise ValueError(f"Missing second-clock labels for {key}")
        original = stock[key]
        ends, history, following, labels, gaps, _ = case_features(row, original, asr[key], align[key])
        quiet = quiet_positions(history)
        active = quiet & np.isfinite(following).all(axis=1)
        edges = np.asarray(packet_boundaries(original["native_decoder_batches"], original["replay_samples"]))
        eligible = np.column_stack([active & centered_quiet(quiet, ends, edges, width // 10)
                                    for width in QUIET_WINDOWS_MS])
        native = native_context(original, ends, tokenizer)[:, :len(NATIVE_FEATURES) +
                                                             len(LEXICAL_FEATURES) * len(TOKEN_OFFSETS)]
        tempo = temporal_context(original, ends, history)
        base = np.column_stack((history, following, native, tempo))
        acoustic = np.column_stack(projected_acoustic_context(original, ends, folder, projection)).astype(np.float64)
        packets = np.searchsorted(edges, ends, side="left")
        parts.append((base, acoustic, labels, gaps, np.full(len(ends), key), ends, quiet, eligible, packets))
        print(f"progress {done}/{total} {key}", flush=True)
    return parts


def training_rows(args, tokenizer):
    registration, stock, reviewed, asr, align = bound_clocks(args)
    extra = supplemental_clocks(args, registration) if args.supplemental else None
    supplemental_count = len(extra[1]) if extra else 0
    total = len(reviewed) + supplemental_count
    parts = trajectory_rows(stock, reviewed, asr, align, args.stock.parent, tokenizer, total)
    primary_count = sum(len(part[2]) for part in parts)
    if extra:
        parts.extend(trajectory_rows(*extra, tokenizer, total, len(reviewed)))
    return primary_count, supplemental_count, tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def evaluate_actions(scores, threshold, centers, labels, parents, gaps):
    chosen = centers[np.isfinite(scores[centers]) & (scores[centers] >= threshold)]
    counts = {kind: int(np.count_nonzero(labels[chosen] == kind)) for kind in ("gap", "speech", "uncertain", "edge")}
    found = len({(parents[i], int(gaps[i])) for i in chosen if labels[i] == "gap"})
    return {"detected_sites": found, "actions": counts}


def finite_threshold(value):
    return float(value) if np.isfinite(value) else None


def speech_threshold(scores, centers, labels):
    speech = scores[centers[labels[centers] == "speech"]]
    return np.nextafter(np.max(speech), np.inf) if len(speech) else -np.inf


def model_weights(pca, scaler, model):
    return {"pca_mean": pca.mean_.tolist(), "pca_components": pca.components_.tolist(),
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def score_cuts(train_model, base, acoustic, labels, proposed, splits):
    out_of_fold = np.full(len(labels), -np.inf)
    for left, right in splits:
        fitting, checking = (np.intersect1d(proposed, group, assume_unique=True) for group in (left, right))
        learned = train_model(base, acoustic, labels, fitting)
        out_of_fold[checking] = predict(base[checking], acoustic[checking], *learned)
    return out_of_fold


def report_variant(base, acoustic, labels, gaps, parents, ends, quiet, eligible, splits, packets=None, span_trigger=False,
                   learn_span_acoustics=False, primary_count=None, supplemental_share=None, supplemental_role="both"):
    primary_count = len(labels) if primary_count is None else primary_count
    assessment = np.arange(len(labels)) < primary_count
    index = np.flatnonzero(eligible)
    primary_index = index[assessment[index]]
    centers = first_centers(eligible & assessment, quiet, parents)
    scores = np.full(len(labels), -np.inf)

    def train_frames(base_features, acoustic_features, categories, indices):
        if supplemental_role == "cuts":
            return fit_model(base_features, acoustic_features, categories, indices[indices < primary_count])
        return fit_model(base_features, acoustic_features, categories, indices, primary_count, supplemental_share)

    def train_cuts(base_features, acoustic_features, categories, indices):
        if supplemental_role == "frames":
            return fit_model(base_features, acoustic_features, categories, indices[indices < primary_count])
        return fit_model(base_features, acoustic_features, categories, indices, primary_count, supplemental_share)

    for left, right in splits:
        training = left[eligible[left]]
        checking = right[eligible[right]]
        pca, scaler, model = train_frames(base, acoustic, labels, training)
        scores[checking] = predict(base[checking], acoustic[checking], pca, scaler, model)

    speech = labels == "speech"
    frame_threshold = max(limit_threshold(scores, speech & assessment, PROTECTED_LIMIT),
                          limit_threshold(scores, (labels != "gap") & assessment, NONPAUSE_LIMIT))
    threshold = max(frame_threshold, speech_threshold(scores, centers, labels))
    result = {
        "eligible_sites": len({(parents[i], int(gaps[i])) for i in primary_index if labels[i] == "gap"}),
        "physical_centers": len(centers), "frame_threshold": finite_threshold(frame_threshold),
        "threshold": finite_threshold(threshold),
        "frame_budget_only": evaluate_actions(scores, frame_threshold, centers, labels, parents, gaps),
        "protected": evaluate_actions(scores, threshold, centers, labels, parents, gaps),
        "frame_at_trigger_threshold": summarize(scores[assessment], frame_threshold, labels[assessment],
                                               parents[assessment], ends[assessment], gaps[assessment]),
        "frame_oof": summarize(scores[assessment], threshold, labels[assessment], parents[assessment],
                               ends[assessment], gaps[assessment]),
        "weights": model_weights(*train_frames(base, acoustic, labels, index)),
    }
    if packets is not None:
        result["buffered"] = {}
        groups = first_packet_groups(eligible, quiet, parents, packets)
        triggers = span_triggers(scores, groups, frame_threshold) if span_trigger else {}
        for name, proposed in buffered_centers(groups, base[:, 0]).items():
            shared_threshold = max(frame_threshold, speech_threshold(scores, proposed, labels))
            admitted = proposed[scores[proposed] >= frame_threshold]
            cut_only = score_cuts(train_cuts, base, acoustic, labels, proposed, splits)
            cut_threshold = speech_threshold(cut_only, admitted, labels)
            result["buffered"][name] = {
                "shared_threshold": finite_threshold(shared_threshold),
                "shared_model_actions": evaluate_actions(scores, shared_threshold, proposed, labels, parents, gaps),
                "cut_threshold": finite_threshold(cut_threshold),
                "cut_model_actions": evaluate_actions(cut_only, cut_threshold, admitted, labels, parents, gaps),
                "cut_weights": model_weights(*train_cuts(base, acoustic, labels, proposed)),
            }
            if triggers:
                cut_scores = {"span_triggers": cut_only}
                if learn_span_acoustics:
                    span_features = np.zeros((len(base), len(SPAN_FEATURES)))
                    span_features[proposed] = span_acoustics(groups, base)
                    conditioned = np.column_stack((base, span_features))
                    cut_scores["acoustic_span_triggers"] = score_cuts(train_cuts, conditioned, acoustic, labels, proposed, splits)
                    result["buffered"][name]["span_weights"] = model_weights(
                        *train_cuts(conditioned, acoustic, labels, proposed)
                    )
                for recipe, decision in cut_scores.items():
                    trigger_results = {}
                    for kind, detected in triggers.items():
                        span_admitted = proposed[detected]
                        cutoff = speech_threshold(decision, span_admitted, labels)
                        trigger_results[kind] = {
                            "threshold": finite_threshold(cutoff),
                            "before_cut_filter": evaluate_actions(decision, -np.inf, span_admitted, labels, parents, gaps),
                            **evaluate_actions(decision, cutoff, span_admitted, labels, parents, gaps),
                        }
                    result["buffered"][name][recipe] = trigger_results
    return result


def train(args):
    fit, _ = fit_receipt(args)
    coverage = read_pinned(args.coverage, args.coverage_sha256)
    if (fit["coverage_sha256"] != args.coverage_sha256 or coverage["split"] != "train"
            or not coverage["passes_support_gate"] or digest(args.tokenizer) != fit["tokenizer_sha256"]
            or any(coverage[name + "_sha256"] != getattr(args, name + "_sha256")
                   for name in ("registration", "stock", "source", "ctc", "whisper"))):
        raise ValueError("Use exactly the admitted 64 training captures and their pinned original clocks")
    primary_count, supplemental_count, rows = training_rows(args, Tokenizer.from_file(str(args.tokenizer)))
    base, acoustic, labels, gaps, parents, ends, quiet, eligible, packets = rows
    # Reuse the original folds, built from the original eligible frames.
    initial = np.flatnonzero(eligible[:primary_count, 0])
    augmentation = primary_count + np.flatnonzero(eligible[primary_count:, 0])
    splits = [(np.r_[initial[left], augmentation], initial[right]) for left, right in GroupKFold(n_splits=4).split(
        initial, groups=parents[initial]
    )]
    required = fit["minimum_oof_detections"]
    variants = {
        str(width): report_variant(base, acoustic, labels, gaps, parents, ends, quiet, eligible[:, column], splits,
                                   packets if args.buffered_centers else None, args.span_trigger, args.span_acoustics,
                                   primary_count, args.supplemental_share, args.supplemental_role)
        for column, width in enumerate(QUIET_WINDOWS_MS)
    }
    scored = []
    for width, variant in variants.items():
        scored.append((width, "first", "shared", variant["protected"]))
        for placement, proposal in variant.get("buffered", {}).items():
            scored.extend((width, placement, fitting, proposal[f"{fitting}_model_actions"])
                          for fitting in ("shared", "cut"))
            scored.extend((width, placement, kind, row) for kind, row in proposal.get("span_triggers", {}).items())
            scored.extend((width, placement, f"span_acoustics_{kind}", row)
                          for kind, row in proposal.get("acoustic_span_triggers", {}).items())
    width, placement, fitting, counts = max(scored, key=lambda choice: (choice[3]["detected_sites"],
                                                                       -choice[3]["actions"]["uncertain"]))
    selected = ({"window_ms": int(width), "placement": placement, "decision_model": fitting}
                if counts["detected_sites"] >= required else None)
    write_json(args.out, {
        "scope": "Script-grouped training comparison on the original 64 Talker clips",
        "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
        "baseline_fit_sha256": args.fit_sha256, "coverage_sha256": args.coverage_sha256,
        "eligible_original_sites": coverage["placement_coverage"]["total"], "required_sites": required,
        "protected_frame_limit": PROTECTED_LIMIT, "total_nonpause_frame_limit": NONPAUSE_LIMIT,
        "maximum_protected_actions": 0, "selected_window_ms": str(selected["window_ms"]) if selected else None,
        "selected": selected, "variants": variants, "span_features": SPAN_FEATURES if args.span_acoustics else (),
        "supplemental_sha256": args.supplemental_sha256, "supplemental_clips": supplemental_count,
        "supplemental_training_share": args.supplemental_share, "supplemental_role": args.supplemental_role,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "coverage", "stock", "registration", "ctc", "whisper-plan", "whisper"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("voice", "source"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--buffered-centers", action="store_true")
    parser.add_argument("--span-trigger", action="store_true", help="Test supporting detections elsewhere in the same packet")
    parser.add_argument("--span-acoustics", action="store_true", help="Use buffered energy and duration in the cut model")
    parser.add_argument("--supplemental", type=Path, help="Pinned manifest of additional verified training-only audio")
    parser.add_argument("--supplemental-sha256")
    parser.add_argument("--supplemental-share", type=float, help="Relative sample weight held by the supplemental corpus")
    parser.add_argument("--supplemental-role", choices=("both", "frames", "cuts"), default="both")
    parser.set_defaults(split="train")
    args = parser.parse_args()
    if args.span_trigger and not args.buffered_centers:
        parser.error("Span triggers require buffered proposed centers")
    if args.span_acoustics and not args.span_trigger:
        parser.error("Span acoustics require a same-packet trigger")
    if bool(args.supplemental) != bool(args.supplemental_sha256):
        parser.error("Pin the supplemental manifest and its digest together")
    if args.supplemental_share is not None and (not args.supplemental or not 0 < args.supplemental_share < 1):
        parser.error("A supplemental training share must be strictly between zero and one")
    if not args.supplemental and args.supplemental_role != "both":
        parser.error("A supplemental role requires a pinned supplemental corpus")
    train(args)
