"""Measure recognized words and CPU deadline coverage on the frozen ICSI drafts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic_ns

from faster_whisper import WhisperModel
import joblib
import numpy as np

from audit_icsi_floor_audio import verified_assets
from fit_icsi_causal_pause import FALSE_RELEASE_LIMIT, FIXED_FAST, KINDS, LEAD, RATE, TAIL
from fit_icsi_lexical_release import CONTROL, MAX_WORDS, WORD, cutoff_at_budget, summarize, word_features
from fit_icsi_stream_floor import read_clip
from screen_extended_spoken_intent import archive_interrupted_append, read_lines
from tool_horizon_recording import file_sha, recording_directory


class PrefixWhisper(WhisperModel):
    """Retain the draft and its feature padding at the encoder boundary."""

    draft_samples = None

    def encode(self, features):
        if self.draft_samples is None:
            raise RuntimeError("a compact encoding needs an explicit draft sample count")
        hop = self.feature_extractor.hop_length
        # Keep the extractor's last padding frame and align to the encoder stride.
        frames = self.draft_samples // hop + 1
        until = (frames + 1) // 2 * 2
        return super().encode(features[..., :until])


def draft_audio(row, assets):
    first = round(row["boundary_s"] * RATE) - LEAD
    asset = assets[row["meeting"], row["channel"]]
    original = read_clip(asset, first, LEAD + TAIL)
    if original is None or sha256(original).hexdigest() != row["headset_slice_sha256"]:
        raise ValueError(f"changed headset recording: {row['act_id']}")
    cutoff_samples = LEAD + round((row["word_cutoff_s"] - row["boundary_s"]) * RATE)
    if not 0 < cutoff_samples <= LEAD + TAIL:
        raise ValueError(f"invalid draft audio cutoff: {row['act_id']}")
    delay_at_draft = row["draft_delay_s"] - row["draft_boundary_error_s"]
    return original[:2 * cutoff_samples], FIXED_FAST - delay_at_draft * 1000


def recognize(asr, pcm):
    wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if isinstance(asr, PrefixWhisper):
        asr.draft_samples = len(wave)
    started = monotonic_ns()
    segments, _ = asr.transcribe(wave, language="en", beam_size=1, temperature=0,
                                 condition_on_previous_text=False, without_timestamps=True)
    words = WORD.findall(" ".join(segment.text for segment in segments).casefold())[-MAX_WORDS:]
    return words, (monotonic_ns() - started) / 1e6


def add_observations(rows, output, asr, model, assets):
    archive_interrupted_append(output)
    previous = read_lines(output)
    cached = {row["index"]: row for row in previous}
    expected = {index for index, row in enumerate(rows) if row.get("word_cutoff_s") is not None}
    if len(cached) != len(previous) or not cached.keys() <= expected:
        raise ValueError("unbound cached lexical observations")
    with output.open("a", encoding="utf-8", buffering=1) as stream:
        for index in sorted(expected):
            pcm, budget_ms = draft_audio(rows[index], assets)
            digest = sha256(pcm).hexdigest()
            if index in cached:
                if cached[index]["pcm_sha256"] != digest or cached[index]["budget_ms"] != budget_ms:
                    raise ValueError("draft audio or deadline changed since recognition")
                continue
            words, elapsed = recognize(asr, pcm)
            logit = float(model.decision_function([word_features(words, True)])[0]) if words else None
            cached[index] = {"index": index, "pcm_sha256": digest, "samples": len(pcm) // 2,
                             "asr_ms": elapsed, "budget_ms": budget_ms, "recognized_words": len(words), "logit": logit}
            stream.write(json.dumps(cached[index], allow_nan=False) + "\n")
    return cached


def evaluate(rows, seen, original_cutoff):
    logits = np.full(len(rows), -np.inf)
    timely = logits.copy()
    for index, row in seen.items():
        if row["logit"] is not None:
            logits[index] = row["logit"]
            if row["asr_ms"] <= row["budget_ms"]:
                timely[index] = row["logit"]
    calibration_negative = [row["split"] == "calibration" and row["kind"] == KINDS[0] for row in rows]
    arms = {"recognized_original_cutoff": (logits, original_cutoff),
            "recognized_recalibrated": (logits, cutoff_at_budget(logits[calibration_negative], FALSE_RELEASE_LIMIT)),
            "recognized_within_budget": (timely, cutoff_at_budget(timely[calibration_negative], FALSE_RELEASE_LIMIT))}
    for index, row in enumerate(rows):
        for name, (scores, cutoff) in arms.items():
            score = scores[index]
            row["scores"][name] = float(score) if np.isfinite(score) else None
            row["releases"][name] = bool(np.isfinite(score) and score >= cutoff)
    return summarize(rows, (CONTROL, "lexical", *arms)), {name: cutoff for name, (_, cutoff) in arms.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "recognizer", "inventory", "index", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--compact-prefix", action="store_true")
    args = parser.parse_args()
    original = json.loads((args.fit / "result.json").read_text())
    checkpoint = args.fit / "lexical.joblib"
    model_path = args.recognizer / "model.bin"
    if (file_sha(model_path) != args.model_sha256 or original["sources"]["index"] != file_sha(args.index)):
        raise ValueError("recognizer weights or headset index differ from the pinned sources")
    assets = verified_assets(args.index, args.inventory)
    paths = (model_path, args.inventory, args.index, args.fit / "result.json", checkpoint,
             *sorted(path for path in args.recognizer.iterdir() if path.suffix in {".json", ".txt"}))
    encoder_input = "available_draft_frames" if args.compact_prefix else "padded_30_seconds"
    identity = {"encoder_input": encoder_input, "source_digests": {str(path.resolve()): file_sha(path) for path in paths}}
    with recording_directory(args.out, identity, resume=True):
        result = args.out / "result.json"
        if result.is_file():
            return
        lexical = joblib.load(checkpoint)
        if lexical["cutoff"] != original["cutoffs"]["lexical"] or lexical["max_words"] != MAX_WORDS:
            raise ValueError("lexical checkpoint differs from the frozen fit")
        recognizer_type = PrefixWhisper if args.compact_prefix else WhisperModel
        recognizer = recognizer_type(str(args.recognizer), device="cpu", compute_type="int8", cpu_threads=2,
                                     local_files_only=True)
        recognize(recognizer, bytes(RATE * 2))
        rows = [row for row in original["rows"] if row["split"] in {"calibration", "test"}]
        seen = add_observations(rows, args.out / "observations.jsonl", recognizer, lexical["model"], assets)
        outcomes, cutoffs = evaluate(rows, seen, lexical["cutoff"])
        percentiles = np.percentile([row["asr_ms"] for row in seen.values()], [50, 95]).tolist()
        report = {
            "scope": "CPU recognition on isolated frozen headset prefixes, with an observed decoder time limit",
            "encoder_input": encoder_input,
            "recognized": len(seen), "within_budget": sum(row["asr_ms"] <= row["budget_ms"] for row in seen.values()),
            "recognition_ms": dict(zip(("p50", "p95"), percentiles, strict=True)),
            "cutoffs": cutoffs, "results": outcomes, "rows": rows,
        }
        with NamedTemporaryFile(mode="w", dir=args.out, encoding="utf-8", delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        Path(stream.name).replace(result)


if __name__ == "__main__":
    main()
