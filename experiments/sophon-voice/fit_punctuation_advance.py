"""Fit a native punctuation exit decision on paired human phrase endings."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_endpoint_readout import lexical_end
from prepare_talker_codec_alignment import emitted_codes
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.pause_advance import PREVIOUS_FRAME_RANK, PROJECTION_SEED, previous_frame_projection
from training_suite.training.sophon_voice.punctuation_advance import punctuation_suffix


@dataclass
class Ending:
    identifier: str
    speaker: str
    script: tuple
    ticks: np.ndarray
    features: np.ndarray
    eligible: np.ndarray
    last_word: float
    deadline: float
    stock_end: float


def ending_features(row, path, suffix):
    if digest(path) != row["latent_sha256"]:
        raise ValueError(f"Archived latent frames changed for {row['id']}")
    cursors = np.asarray(row["text_alignment"]["pre_step_cursors"])
    frames = load_file(path)["frames"].astype(np.float32)
    if (len(frames) != len(cursors) or emitted_codes(len(frames)) * 960 != row["replay_samples"]
            or frames.ndim != 2 or not np.isfinite(frames).all()):
        raise ValueError("Saved native frame or PCM clock differs")
    positions = np.arange(len(cursors))
    entered = np.maximum.accumulate(np.where(np.r_[True, cursors[1:] != cursors[:-1]], positions, 0))
    # Learn acoustic completion over the approach to EOS. The runtime can
    # request this same prediction on a punctuation frame after a cursor jump.
    first_terminal = max(len(row["text_alignment"]["token_ids"]) - 4, 0)
    selected = positions[(cursors >= first_terminal) & (positions > 0)]
    projected = frames[selected - 1] @ previous_frame_projection(frames.shape[-1])
    features = np.column_stack((np.log1p(selected - entered[selected]), projected))
    ticks = np.asarray([emitted_codes(int(position)) * .04 for position in selected])
    return ticks, features, np.isin(cursors[selected], suffix), frames.shape[-1]


def load_corpus(plan, tokenizer, marker, excluded_scripts, *, features_for=ending_features):
    groups = {"train": [], "validation": []}
    misses = Counter()
    voice = width = None
    for source in plan["sources"]:
        directory = Path(source["stock"])
        capture = read_pinned(directory / "summary.json", source["summary_sha256"])
        identity = read_pinned(directory / "source.json", source["source_sha256"])
        voice = identity["voice_sha256"] if voice is None else voice
        if (voice != identity["voice_sha256"] or identity.get("arm", "stock") != "stock"
                or capture["completed"] != capture["replay_exact"]):
            raise ValueError("Use the same original Talker voice and an exact replay")
        native = {row["id"]: row for row in capture["rows"]}
        ctc = read_pinned(directory.parent / "ctc/summary.json", source["ctc_sha256"])
        timings = {(row["parent"], row["label"]): row for row in ctc["rows"]}
        for part, entries in plan["groups"].items():
            for item in entries:
                if item["source"] != source["name"]:
                    continue
                key = item["id"]
                row = native[key]
                script = tuple(words(MARKUP.sub("", row["tagged_text"])))
                if script in excluded_scripts:
                    misses["held_script"] += 1
                    continue
                human, stock = (timings[key, name] for name in ("human", "native"))
                word_end, human_end = lexical_end(stock, list(script)), lexical_end(human, list(script))
                if word_end is None or human_end is None:
                    misses["word_clock"] += 1
                    continue
                stock_end = row["replay_samples"] / 24000
                if (row["waveform_sha256"] != stock["hash"] or not row["native_replay_exact"]
                        or abs(stock["seconds"] - stock_end) > 1e-6 or not 0 < human_end <= human["seconds"]
                        or not 0 < word_end <= stock_end):
                    raise ValueError("Paired human timing and native audio differ")
                suffix = punctuation_suffix(row["text_alignment"]["token_ids"], tokenizer, marker)
                ticks, features, eligible, source_width = features_for(row, directory / f"{key}.safetensors", suffix)
                if not len(ticks):
                    misses["no_terminal_states"] += 1
                    continue
                width = source_width if width is None else width
                if source_width != width:
                    raise ValueError("Previous native frame geometry changed")
                deadline = word_end + human["seconds"] - human_end
                groups[part].append(Ending(key, human["speaker"], script, ticks, features, eligible,
                                           word_end, deadline, stock_end))
    train, validation = groups["train"], groups["validation"]
    held_speakers, held_scripts = {item.speaker for item in validation}, {item.script for item in validation}
    groups["train"] = [item for item in train if item.speaker not in held_speakers and item.script not in held_scripts]
    misses["validation_overlap"] = len(train) - len(groups["train"])
    if not validation or len({item.speaker for item in groups["train"]}) < 2:
        raise ValueError(f"Too few disjoint ending cases: {len(groups['train'])} train and {len(validation)} validation; {dict(misses)}")
    return groups, misses, voice, width


def cadence_endings(path, pin, tokenizer, marker, excluded_scripts, voice, width, held_speakers, held_scripts,
                    *, features_for=ending_features):
    archive = read_pinned(path, pin)
    directory = path.parent
    capture = directory / "stock"
    stock_source = capture / "source.json"
    stock_manifests = capture / "summary.json"
    source_pin, stock_pin = digest(stock_source), digest(stock_manifests)
    source = read_pinned(stock_source, source_pin)
    stock = read_pinned(stock_manifests, stock_pin)
    if source["voice_sha256"] != voice or source["arm"] != "stock" or stock["completed"] != stock["replay_exact"]:
        raise ValueError("The additional cadence archive requires stock exact replay on the same conditioning voice")
    rows = {row["id"]: row for row in stock["rows"]}
    clocks = {arm: {row["parent"]: row for row in read_pinned(directory / f"{arm}-clock/recognition/summary.json",
                                                             archive["input_sha256"][arm])["rows"]}
              for arm in ("native", "human")}
    endings, admitted = [], set()
    for pair in archive["qualified"]:
        reference, speaker = pair["native_reference"], pair["speaker_id"]
        row = rows[reference]
        script = tuple(words(MARKUP.sub("", row["tagged_text"])))
        if (pair["split"] != "train" or reference in admitted or speaker in held_speakers
                or script in held_scripts or script in excluded_scripts or len(script) < 2):
            continue
        anchors = pair["anchors"]
        if [item["word_index"] for item in anchors[-2:]] != [len(script) - 2, len(script) - 1]:
            continue
        native, human = clocks["native"][reference], clocks["human"][pair["neutral"]]
        word_end, human_end = anchors[-1]["native"]["end_s"], anchors[-1]["human_neutral"]["end_s"]
        stock_end = row["replay_samples"] / 24000
        if (row["waveform_sha256"] != native["hash"] or abs(stock_end - native["seconds"]) > 1e-6
                or not 0 < human_end <= human["seconds"] or not 0 < word_end <= stock_end):
            raise ValueError(f"Cadence audio or timing differs for {reference}")
        suffix = punctuation_suffix(row["text_alignment"]["token_ids"], tokenizer, marker)
        ticks, features, eligible, origin_width = features_for(row, capture / f"{reference}.safetensors", suffix)
        if origin_width != width:
            raise ValueError("The additional voice archive changed native frame geometry")
        if len(ticks):
            endings.append(Ending(reference, speaker, script, ticks, features, eligible,
                                  word_end, word_end + human["seconds"] - human_end, stock_end))
            admitted.add(reference)
    return endings, {"registration_sha256": pin, "source_sha256": source_pin, "capture_sha256": stock_pin,
                     "recordings": len(endings), "speakers": len({row.speaker for row in endings})}


def fit(rows):
    features = np.concatenate([row.features for row in rows])
    ready = np.concatenate([row.ticks >= row.deadline for row in rows])
    weights = np.concatenate([np.full(len(row.ticks), 1. / len(row.ticks)) for row in rows])
    if len(np.unique(ready)) != 2:
        raise ValueError("Fit needs both pre-completion and ready frames")
    scaler = StandardScaler().fit(features, sample_weight=weights)
    model = LogisticRegression(C=.15, class_weight="balanced", max_iter=300).fit(
        scaler.transform(features), ready, sample_weight=weights / weights.mean())
    coefficient = model.coef_[0] / scaler.scale_
    return coefficient, float(model.intercept_[0] - scaler.mean_ @ coefficient)


def posterior(model, row):
    return expit(row.features @ model[0] + model[1])


def evaluate(rows, scores, threshold, *, punctuation_only=False):
    decisions = []
    for row, scores_for_row in zip(rows, scores, strict=True):
        ready = scores_for_row >= threshold
        positions = np.flatnonzero(ready & row.eligible if punctuation_only else ready)
        decision = float(row.ticks[positions[0]]) if len(positions) else None
        decisions.append({"id": row.identifier, "frames": len(row.ticks), "word_end_s": row.last_word,
                          "human_aligned_deadline_s": row.deadline, "original_end_s": row.stock_end,
                          "exit_ready_s": decision})
    chosen = [row for row in decisions if row["exit_ready_s"] is not None]
    return {"cases": len(rows), "eligible_cases": sum(item.eligible.any().item() for item in rows), "triggered": len(chosen),
            "before_last_word": sum(row["exit_ready_s"] < row["word_end_s"] for row in chosen),
            "before_human_aligned_deadline": sum(row["exit_ready_s"] < row["human_aligned_deadline_s"] for row in chosen),
            "rows": decisions}


def main(args):
    if digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("Use the native audited tokenizer")
    plan = read_pinned(args.plan, args.plan_sha256)
    excluded = {tuple(words(MARKUP.sub("", text))) for path, pin in args.exclude_panel
                for _, _, text in read_pinned(Path(path), pin)}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    groups, misses, voice, width = load_corpus(plan, tokenizer, args.cue_token, excluded)
    train, validation = groups["train"], groups["validation"]
    supplement = None
    if args.cadence:
        path, pin = args.cadence
        more, supplement = cadence_endings(Path(path), pin, tokenizer, args.cue_token, excluded, voice, width,
                                            {row.speaker for row in validation}, {row.script for row in validation})
        existing = {row.script for row in train}
        new_take = [row for row in more if row.script not in existing]
        train.extend(new_take)
        supplement["admitted"] = len(new_take)
    print(f"1/3 Scored training admission: {len(train)} train, {len(validation)} validation, exclusions {dict(misses)}", flush=True)
    folds = [None] * len(train)
    splitter = GroupKFold(n_splits=min(4, len({row.speaker for row in train})))
    for fitted, checking in splitter.split(train, groups=[row.speaker for row in train]):
        model = fit([train[index] for index in fitted])
        for index in checking:
            folds[index] = posterior(model, train[index])
    premature = [values[row.ticks < row.deadline] for row, values in zip(train, folds, strict=True)]
    threshold = float(np.nextafter(np.concatenate(premature).max(), np.inf))
    train_score = evaluate(train, folds, threshold)
    model = fit(train)
    print(f"2/3 Fitted final punctuation classifier at speaker-fold threshold {threshold:.6f}", flush=True)
    validation_scores = [posterior(model, row) for row in validation]
    validation_score = evaluate(validation, validation_scores, threshold)
    punctuation_score = evaluate(validation, validation_scores, threshold, punctuation_only=True)
    qualifies = (0 < threshold < 1 and punctuation_score["triggered"] > 0
                 and punctuation_score["before_human_aligned_deadline"] == 0)
    write_json(args.out, {"scope": "Previous native speech frame and dwell near the utterance end; readiness scores precede punctuation-only waveform replay.",
                          "source_plan_sha256": args.plan_sha256, "excluded_panel_sha256": [pin for _, pin in args.exclude_panel],
                          "tokenizer_sha256": args.tokenizer_sha256, "voice_sha256": voice, "cue_token": args.cue_token,
                          "model": {"weights": model[0].tolist(), "bias": model[1], "threshold": threshold,
                                    "projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED, "width": width}},
                          "excluded": dict(misses), "cadence_archive": supplement, "speaker_folds": train_score,
                          "validation": validation_score,
                          "punctuation_validation": punctuation_score,
                          "qualifies_for_native_replay": qualifies})
    print(f"3/3 Punctuation timing screen: {punctuation_score['triggered']}/{punctuation_score['eligible_cases']}, "
          f"early {punctuation_score['before_human_aligned_deadline']}, qualifying {qualifies}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "tokenizer-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--exclude-panel", nargs=2, metavar=("PANEL", "SHA256"), action="append", required=True)
    parser.add_argument("--cadence", nargs=2, metavar=("REGISTERED_WORD_TARGETS", "SHA256"))
    parser.add_argument("--cue-token", type=int, required=True)
    main(parser.parse_args())
