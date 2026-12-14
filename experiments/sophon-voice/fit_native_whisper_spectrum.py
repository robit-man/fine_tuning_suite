"""Learn a local decoder-mel residual from same-actor neutral and whispered words."""

import re
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from compare_native_vocoder_energy import load_model
from probe_native_whisper_excitation import (
    RATE,
    active_voicing,
    read_audio,
    render_original,
    wav,
)
from sklearn.linear_model import Ridge
from whisper_guard_features import (
    BAND_TEXTURE,
    BAND_TEXTURE_HISTORY,
    BAND_TEXTURE_RELATIVE_ENVELOPE,
    ENVELOPE_TIMES_MS,
    FEATURE_WIDTHS,
    HISTORY,
    HISTORY_FRAMES,
    MEL_FRAME_MS,
    TRENDS,
    TREND_GAIN,
    TREND_LIMIT,
    EnvelopeState,
    band_texture,
    difference,
    hysteresis,
    portable_logits,
    trend_scores,
    with_history,
)

from training_suite.evals.transcription import word_error_rate


@dataclass
class SpectralStreamState:
    previous_shape: np.ndarray | None = None
    peak_level: float = -float("inf")
    guard_history: np.ndarray | None = None
    guard_envelope: EnvelopeState | None = None
    guard_was_active: bool = False
    guard_previous_score: float | tuple[float, ...] | None = None
    guard_latch: bool = False
    onset_age: int | None = None


@dataclass(frozen=True)
class OpeningSpectrum:
    frames: int
    weights: dict[str, np.ndarray]

    def __post_init__(self):
        if type(self.frames) is not int or self.frames <= 0:
            raise ValueError("The spectral fade requires a positive duration in native mel frames")

    def adjust(self, change, features, fade, limit):
        endpoint = np.einsum("fi,bi->fb", features, self.weights["coef"], dtype=np.float64)
        endpoint += self.weights["bias"]
        bound_change(endpoint, limit)
        return change + fade[:, None] * (endpoint - change)


MAX_OPENING_CONTRAST = .2


@dataclass(frozen=True)
class OpeningContrast:
    frames: int
    amounts: tuple[float, float]

    def __post_init__(self):
        if (type(self.frames) is not int or self.frames <= 0 or len(self.amounts) != 2
                or not np.isfinite(self.amounts).all() or sum(map(abs, self.amounts)) > MAX_OPENING_CONTRAST):
            raise ValueError("Use two finite opening contrast amounts within the bounded causal fade")

    def adjust(self, change, features, fade, limit):
        """Turn the opening correction relative to the stock spectral shape and motion."""
        bands = change.shape[1]
        axes = features.reshape(len(features), 2, bands).astype(np.float64)
        axes -= axes.mean(axis=-1, keepdims=True)
        axis_energy = np.einsum("fab,fab->fa", axes, axes)
        along = np.einsum("fb,fab->fa", change, axes) / np.maximum(axis_energy, 1e-12)
        delta = np.einsum("fa,a,fab->fb", along, np.asarray(self.amounts), axes)
        adjusted = change - fade[:, None] * delta
        old_norm = np.sqrt(np.einsum("fb,fb->f", change, change))
        new_norm = np.sqrt(np.einsum("fb,fb->f", adjusted, adjusted))
        adjusted *= (old_norm / np.maximum(new_norm, 1e-12))[:, None]
        return bound_change(adjusted, limit)


@dataclass(frozen=True)
class OpeningContrastProfile:
    frames: int
    strengths: tuple[float, float]
    amounts: tuple[tuple[float, float], tuple[float, float]]

    def __post_init__(self):
        if (len(self.strengths) != 2 or len(self.amounts) != 2 or not np.isfinite(self.strengths).all()
                or not 0 < self.strengths[0] < self.strengths[1]):
            raise ValueError("Use two ordered positive opening contrast strengths")
        for amounts in self.amounts:
            OpeningContrast(self.frames, amounts)

    def at_strength(self, strength):
        low, high = self.strengths
        first, last = self.amounts
        if strength <= low:
            return OpeningContrast(self.frames, first)
        if strength >= high:
            return OpeningContrast(self.frames, last)
        fraction = (strength - low) / (high - low)
        return OpeningContrast(self.frames, tuple(a + fraction * (b - a) for a, b in zip(first, last, strict=True)))


def opening_fade(active, state, frames):
    """Count elapsed frames from first activity, including subsequent gaps."""
    age = state.onset_age
    if age is None:
        starts = np.flatnonzero(active)
        if not len(starts):
            return np.zeros(len(active))
        age = -int(starts[0])
    state.onset_age = age + len(active)
    return np.clip(1. - (age + np.arange(len(active))) / frames, 0., 1.)


class WhisperVoicingGuard:
    def __init__(self, receipt):
        self.feature = receipt["feature"]
        if self.feature not in FEATURE_WIDTHS:
            raise ValueError("Unknown causal mel feature in the fitted whisper guard")
        self.history_frames = None
        self.envelope_decay = None
        if self.feature in (BAND_TEXTURE_HISTORY, BAND_TEXTURE_RELATIVE_ENVELOPE):
            self.history_frames = receipt["history_frames"]
            if type(self.history_frames) is not int or self.history_frames not in HISTORY_FRAMES:
                raise ValueError("Invalid whisper guard lookback")
        if self.feature == BAND_TEXTURE_RELATIVE_ENVELOPE:
            time_ms = receipt["envelope_time_ms"]
            self.floor = float(receipt["activity_floor_log_mel"])
            self.margin = float(receipt["inactive_log_mel_margin"])
            if type(time_ms) is not int or time_ms not in ENVELOPE_TIMES_MS or not np.isfinite([self.floor, self.margin]).all():
                raise ValueError("Invalid whisper guard envelope calibration")
            self.envelope_decay = np.exp(-MEL_FRAME_MS / time_ms)
        gate = receipt["gate"]
        self.threshold = float(gate["threshold"])
        self.network = None
        if "linear_coef" in gate:
            self._load_nonlinear(gate)
            return
        self.coef = np.asarray(gate["coef"], dtype=np.float64)
        self.intercept = float(gate["intercept"])
        if self.coef.shape != (FEATURE_WIDTHS[self.feature],) or not all(
            np.isfinite(value).all() for value in (self.coef, self.intercept, self.threshold)
        ):
            raise ValueError("Invalid fitted whisper guard")

    def _load_nonlinear(self, gate):
        if self.feature != BAND_TEXTURE_RELATIVE_ENVELOPE:
            raise ValueError("The nonlinear whisper guard requires the causal relative envelope")
        network = {key: np.asarray(gate[key], dtype=np.float64)
                   for key in ("linear_coef", "linear_bias", "hidden_coef", "hidden_bias", "output_coef")}
        hidden = network["hidden_coef"]
        width = FEATURE_WIDTHS[self.feature]
        if (network["linear_coef"].shape != (width,) or network["linear_bias"].ndim != 0
                or hidden.ndim != 2 or hidden.shape[0] == 0 or hidden.shape[1] != width
                or network["hidden_bias"].shape != (hidden.shape[0],)
                or network["output_coef"].shape != (hidden.shape[0],)
                or not all(np.isfinite(values).all() for values in network.values())
                or not np.isfinite(self.threshold)):
            raise ValueError("Invalid nonlinear whisper guard coefficients")
        margins = np.asarray(gate["hysteresis_margins"], dtype=np.float64)
        if margins.shape != (2,) or not np.isfinite(margins).all() or (margins < 0.).any():
            raise ValueError("Invalid nonlinear whisper guard hysteresis")
        trend = gate.get("score_trend", {})
        self.trend = trend.get("mode")
        if trend and (self.trend not in TRENDS or trend.get("gain") != TREND_GAIN or trend.get("limit") != TREND_LIMIT
                      or trend.get("history_frames") != HISTORY.get(self.trend)):
            raise ValueError("Invalid nonlinear whisper guard score trend")
        self.network = network
        self.hysteresis_margins = tuple(margins)

    def __call__(self, features, *, state=None, levels=None):
        if self.feature == BAND_TEXTURE:
            features = band_texture(features)
        elif self.history_frames is not None:
            texture = band_texture(np.ascontiguousarray(features))
            previous = None if state is None else state.guard_history
            contextual, history = with_history(texture, self.history_frames, previous)
            if state is not None:
                state.guard_history = history
            if self.envelope_decay is not None:
                if levels is None:
                    raise ValueError("The relative spectral envelope requires the original frame levels")
                envelope = state.guard_envelope if state is not None and state.guard_envelope is not None else EnvelopeState()
                if self.network is not None:
                    peak = np.maximum.accumulate(levels)
                    np.maximum(peak, envelope.peak, out=peak)
                    active = levels >= np.maximum(self.floor, peak - self.margin)
                relative = difference(features[:, :80], levels, self.envelope_decay, self.floor, self.margin, envelope)
                contextual = np.column_stack((contextual, relative))
                if state is not None:
                    state.guard_envelope = envelope
            features = contextual
        if self.network is not None:
            if not len(features):
                return np.empty(0, dtype=np.bool_)
            was_active = state.guard_was_active if state is not None else False
            start = np.r_[not was_active, ~active[:-1]] | ~active
            scores = portable_logits(features, self.network)
            previous = state.guard_previous_score if state is not None else None
            scores, previous = trend_scores(scores, active, start, self.trend, previous)
            latch = state.guard_latch if state is not None else False
            retained, latch = hysteresis(scores, active, start, self.threshold, *self.hysteresis_margins, latch)
            if state is not None:
                state.guard_was_active = bool(active[-1])
                state.guard_previous_score = previous
                state.guard_latch = latch
            return retained
        scores = np.einsum("fi,i->f", features, self.coef, dtype=np.float64) + self.intercept
        return scores >= self.threshold


def frame_context(mel, previous_shape=None):
    shape = mel - mel.mean(axis=1, keepdims=True)
    previous = np.vstack([shape[:1] if previous_shape is None else previous_shape, shape[:-1]])
    return np.column_stack((shape, shape - previous))


def source_mel(path, pin):
    from torchaudio.functional import resample
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram

    audio = torch.from_numpy(read_audio(path, pin))[None]
    wave = resample(resample(audio, RATE, 16000), 16000, RATE)
    mel = mel_spectrogram(wave, n_fft=1920, num_mels=80, sampling_rate=RATE,
                         hop_size=480, win_size=1920, fmin=0, fmax=None, center=False)
    return mel[0].T.numpy()


def paired_frames(neutral, whispered, words):
    neutral_time = (np.arange(len(neutral)) + .5) * .02
    whispered_time = (np.arange(len(whispered)) + .5) * .02
    context = frame_context(neutral)
    samples = []
    for word in words:
        left, right = (word["neutral"][field] for field in ("start_s", "end_s"))
        target_start, target_end = (word["directed"][field] for field in ("start_s", "end_s"))
        offsets = np.flatnonzero((neutral_time >= left) & (neutral_time < right))
        if len(offsets) < 2 or target_start < whispered_time[0] or target_end > whispered_time[-1]:
            continue
        progress = (neutral_time[offsets] - left) / (right - left)
        target_time = target_start + (target_end - target_start) * progress
        desired = np.column_stack([np.interp(target_time, whispered_time, band) for band in whispered.T])
        residual = desired - neutral[offsets]
        residual -= residual.mean(axis=1, keepdims=True)
        samples.append((context[offsets], residual))
    return samples


def fit_residual(examples, alpha, *, balance_actors=False):
    values, targets, weights, coverage = [], [], [], {}
    actors = Counter(actor for _, actor, _ in examples) if balance_actors else {}
    for key, actor, matches in examples:
        if len(matches) < 3:
            raise ValueError(f"Insufficient matched words for {key}")
        coverage[key] = {"words": len(matches), "frames": sum(len(a) for a, _ in matches)}
        pair_weight = 1 / (len(actors) * actors[actor]) if actors else 1 / len(examples)
        for features, residual in matches:
            values.extend(features)
            targets.extend(residual)
            weights.extend([pair_weight / (len(matches) * len(features))] * len(features))
    design, response, weights = map(np.asarray, (values, targets, weights))
    scales = np.maximum(.1, np.sqrt(np.average(design ** 2, weights=weights, axis=0)))
    estimator = Ridge(alpha=alpha)
    estimator.fit(design / scales, response, sample_weight=weights)
    predicted = estimator.predict(design / scales)
    return {"coef": estimator.coef_ / scales, "bias": estimator.intercept_}, {
        "before_mae": float(np.average(np.abs(response).mean(axis=1), weights=weights)),
        "after_mae": float(np.average(np.abs(predicted - response).mean(axis=1), weights=weights)),
        "coverage": coverage,
    }


def fit_adapter(human, references, ids, alpha, *, balance_actors=False):
    examples = []
    for key in ids:
        row = human[key]
        neutral, whisper = (source_mel(row[name]["file"], row[name]["sha256"]) for name in ("neutral", "directed"))
        examples.append((key, row["actor"], paired_frames(neutral, whisper, references[key]["word_anchors"])))
    return fit_residual(examples, alpha, balance_actors=balance_actors)


def bound_change(change, limit):
    change -= change.mean(axis=1, keepdims=True)
    change *= limit / np.maximum(limit, np.abs(change).max(axis=1, keepdims=True))
    return change


def adapter_change(mel, weights, limit, inactive_margin, *, causal_floor=None, state=None, guard=None, opening=None,
                   phonation=None):
    if state is not None and causal_floor is None:
        raise ValueError("Streaming state requires the causal activity floor")
    if opening is not None and state is None:
        raise ValueError("The opening spectral fade requires causal streaming state")
    original = mel.T.numpy()
    if not len(original):
        return torch.zeros_like(mel)
    if state is not None:
        original = np.ascontiguousarray(original)
    features = frame_context(original, state.previous_shape if state is not None else None)
    if state is None:
        change = features @ weights["coef"].T + weights["bias"]
    else:
        # The reduction order must be independent of the number of frames in a packet.
        change = np.einsum("fi,bi->fb", features, weights["coef"], dtype=np.float64) + weights["bias"]
    bound_change(change, limit)
    level = original.mean(axis=1)
    if causal_floor is None:
        cutoff = level.max() - inactive_margin
    else:
        peak = np.maximum.accumulate(level)
        if state is not None:
            np.maximum(peak, state.peak_level, out=peak)
            state.peak_level = float(peak[-1])
            state.previous_shape = features[-1, :original.shape[1]].copy()
        cutoff = np.maximum(peak - inactive_margin, causal_floor)
    active = level >= cutoff
    if opening is not None:
        fade = opening_fade(active, state, opening.frames)
        local = fade > 0.
        if local.any():
            change[local] = opening.adjust(change[local], features[local], fade[local], limit)
    change[~active] = 0.
    if guard is not None:
        retained = guard(features, state=state, levels=level) if isinstance(guard, WhisperVoicingGuard) else guard(features)
        change[~retained] = 0.
    if phonation is not None:
        change *= phonation(features)[:, None]
        bound_change(change, limit)
    return torch.from_numpy(change.T)


def add_spectral_change(mel, strength, change):
    return torch.from_numpy((mel.numpy() + strength * change.numpy()).astype(np.float32))


def apply_adapter(mel, weights, limit, inactive_margin, *, strength=1., causal_floor=None, state=None, guard=None,
                  opening=None, phonation=None):
    change = adapter_change(mel, weights, limit, inactive_margin, causal_floor=causal_floor, state=state, guard=guard,
                            opening=opening, phonation=phonation)
    return add_spectral_change(mel, strength, change) if mel.shape[-1] else mel


def input_file(item):
    return read_pinned(Path(item["path"]), item["sha256"])


def build(args, config):
    source = config["sources"]
    phonation = input_file(source["phonation"])
    base_source = phonation["sources"]
    original = input_file(source["original_render"])
    if original["registration_sha256"] != source["phonation"]["sha256"]:
        raise ValueError("Original HiFT captures require the exact registered phonation plan")
    human = {row["id"]: row for row in input_file(base_source["human"])["rows"]}
    anchors = input_file(base_source["mels"])
    mels = {row["id"]: row for row in anchors["rows"]}
    references = {row["id"]: row for row in input_file(source["proposal_word_clocks"])["rows"]}
    prior = {row["id"]: row for row in original["rows"]}
    proposal = [key for key in phonation["cases"] if human[key]["split"] == "proposal"]
    transfer = [key for key in phonation["cases"] if human[key]["split"] == "transfer"]
    if not proposal or not transfer or {human[k]["text_sha256"] for k in proposal} & {human[k]["text_sha256"] for k in transfer}:
        raise ValueError("The transfer scripts must be separate from proposal training")
    torch.set_num_threads(2)
    args.out.mkdir(mode=0o700)
    weights, diagnostics = fit_adapter(human, references, proposal, config["alpha"])
    checkpoint = args.out / "spectral-residual.npz"
    np.savez(checkpoint, **weights)
    print(f"Trained on {len(proposal)} source scripts. Relative-mel training errors {diagnostics['before_mae']:.4f} and "
          f"{diagnostics['after_mae']:.4f}.", flush=True)
    vocoder = input_file(base_source["vocoder"])
    audit = input_file(base_source["native_audit"])
    model, excitation = load_model(Path(vocoder["upstream"]), audit, Path(vocoder["weights"]), vocoder["phase_seed"])
    ctc, whisper, rows = [], [], []
    mel_root = Path(base_source["mels"]["path"]).parent
    with torch.inference_mode():
        for index, key in enumerate(phonation["cases"], 1):
            row = mels[key]
            path = mel_root / row["mel"]
            if digest(path) != row["mel_sha256"]:
                raise ValueError(f"Native mel changed for {key}")
            base = torch.from_numpy(np.load(path, allow_pickle=False)).float()
            modified = apply_adapter(base, weights, config["max_log_mel_delta"], config["inactive_log_mel_margin"])
            pcm = render_original(model, excitation, modified, vocoder["phase_seed"] + index)
            if pcm.numel() != row["pcm_samples"]:
                raise ValueError(f"The adapter changed the native speech clock for {key}")
            file = args.out / f"{key}.wav"
            signal = wav(file, pcm.numpy())
            checksum = digest(file)
            baseline = prior[key]
            rows.append({"id": key, "split": human[key]["split"], "reference": human[key]["text"], "actor": human[key]["actor"],
                         "baseline_sha256": baseline["arms"]["original"]["waveform_sha256"],
                         "baseline_voiced": baseline["arms"]["original"]["active_fraction_voiced"],
                         "human_delta": baseline["human_whisper"]["active_fraction_voiced"]
                                                - baseline["human_neutral"]["active_fraction_voiced"],
                         "adapted": active_voicing(signal), "word_clock_sha256": checksum, "samples": len(signal)})
            ctc.append({"parent": key, "review_stratum": human[key]["split"], "speaker": "stock",
                        "annotation": human[key]["text"], "playback": {"file": file.name, "sha256": checksum}})
            whisper.append({"id": key, "text": human[key]["text"], "file": file.name, "waveform_sha256": checksum,
                            "samples": len(signal), "language": "en", "max_arrival_gap_ms": None})
            print(f"{index}/{len(phonation['cases'])} {key}", flush=True)
    write_json(args.out / "ctc.json", {"review": ctc})
    write_json(args.out / "whisper.json", {"cases": whisper})
    write_json(args.out / "capture.json", {"registration_sha256": args.registration_sha256, "training": diagnostics,
                                          "checkpoint_sha256": digest(checkpoint), "voice_sha256": anchors["voice_sha256"],
                                          "rows": rows})


def score(args, config):
    captures = read_pinned(args.capture, args.capture_sha256)
    original = read_pinned(args.original_score, args.original_score_sha256)
    original_plan = config["sources"]["phonation"]
    if (captures["registration_sha256"] != args.registration_sha256
            or original["registration_sha256"] != original_plan["sha256"]
            or original["capture_sha256"] != config["sources"]["original_render"]["sha256"]):
        raise ValueError("The trained and original measures must match the registered renders")
    ctc = {row["parent"]: row for row in read_pinned(args.ctc, args.ctc_sha256)["rows"]}
    whisper = {row["id"]: row for row in read_pinned(args.whisper, args.whisper_sha256)["rows"]}
    baseline = {row["id"]: row["arms"]["original"] for row in original["rows"]}
    rows = captures["rows"]
    if not ctc.keys() == whisper.keys() == baseline.keys() == {row["id"] for row in rows}:
        raise ValueError("Keep the same complete set of native scripts on both word clocks")
    for row in rows:
        key, audio_pin = row["id"], row["word_clock_sha256"]
        a, b = ctc[key], whisper[key]
        if audio_pin != a["hash"] or audio_pin != b["input_sha256"] or row["baseline_sha256"] != baseline[key]["waveform_sha256"]:
            raise ValueError(f"The word clocks changed source audio for {key}")
        count = len(re.findall(r"\w+", row["reference"].casefold()))
        row.update({"reference_words": count, "original_ctc_edits": baseline[key]["ctc_edits"],
                    "original_whisper_edits": baseline[key]["whisper_edits"],
                    "adapted_ctc_edits": round(count * word_error_rate(row["reference"], a["decoded"])),
                    "adapted_whisper_edits": round(count * word_error_rate(row["reference"], b["transcript"])),
                    "delta": row["adapted"]["active_fraction_voiced"] - row["baseline_voiced"]})
    held = [row for row in rows if row["split"] == "transfer"]
    before = sum(abs(row["human_delta"]) for row in held) / len(held)
    after = sum(abs(row["delta"] - row["human_delta"]) for row in held) / len(held)
    summed = {key: sum(row[key] for row in held) for key in ("reference_words", "original_ctc_edits",
               "original_whisper_edits", "adapted_ctc_edits", "adapted_whisper_edits")}
    passes = after < before and all(summed[f"adapted_{name}_edits"] - summed[f"original_{name}_edits"]
                                    <= .015 * summed["reference_words"] for name in ("ctc", "whisper"))
    write_json(args.out, {"scope": config["scope"], "registration_sha256": args.registration_sha256,
                          "original_score_sha256": args.original_score_sha256, "adapted_capture_sha256": args.capture_sha256,
                          "checkpoint_sha256": captures["checkpoint_sha256"], "training": captures["training"],
                          "transfer_cases": len(held), "original_voicing_delta_error": before,
                          "adapted_voicing_delta_error": after, "transfer_words": summed,
                          "transfer_screen_pass": passes, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    review = sub.add_parser("score")
    for command in (fit, review):
        command.add_argument("--registration", type=Path, required=True)
        command.add_argument("--registration-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    for name in ("capture", "original-score", "ctc", "whisper"):
        review.add_argument(f"--{name}", type=Path, required=True)
        review.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    config = read_pinned(args.registration, args.registration_sha256)
    (build if args.command == "fit" else score)(args, config)
