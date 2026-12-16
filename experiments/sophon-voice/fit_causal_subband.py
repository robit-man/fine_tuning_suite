"""Fit a streaming low-frequency PCM correction to the native decoder pulse."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, sosfilt, sosfiltfilt
from safetensors.numpy import load_file, save_file
import torch

from audit_chunk_seams import envelope, local_prominence, pcm16
from audit_opening_breath import digest, read_pinned, write_json
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, packet_modulation


RATE = 600
DECIMATION = SAMPLE_RATE // RATE
LAGS = (0, 1, 2, 4, 8, 16, 32)
BAND = (25, 110)
ANALYSIS = butter(3, BAND, btype="bandpass", fs=SAMPLE_RATE, output="sos")
JOIN_BAND = (22, 85)
JOIN_ANALYSIS = butter(3, JOIN_BAND, btype="bandpass", fs=SAMPLE_RATE, output="sos")
IN_BAND = butter(4, BAND[-1], fs=SAMPLE_RATE, output="sos")
OUT_BAND = butter(4, BAND[-1], fs=RATE, output="sos")
ENVELOPE = butter(1, 12, fs=SAMPLE_RATE, output="sos")
LEVEL_WIDTH = round(.018 * SAMPLE_RATE)
PULSE_TARGET_DB = 2.2


class SubbandCorrection:
    """Keep causal filter state and a one-step interpolation history across PCM chunks."""

    def __init__(self, weights=None):
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        width = 4 * len(LAGS)
        if self.weights is not None and (self.weights.shape != (width,) or not np.isfinite(self.weights).all()):
            raise ValueError("Expected finite weights for the native low-band features")
        self.samples = 0
        self.input_state = np.zeros((len(IN_BAND), 2))
        self.envelope_state = np.zeros((len(ENVELOPE), 2))
        self.output_state = np.zeros((len(OUT_BAND), 2, width))
        self.history = np.zeros(max(LAGS))
        self.coarse_tail = np.zeros((2, width))

    def basis(self, audio):
        pcm = np.asarray(audio, dtype=np.float64)
        if pcm.ndim != 1:
            raise ValueError("The native PCM correction expects a mono chunk")
        if not len(pcm):
            return self.coarse_tail[:0].copy()
        offset = (-self.samples) % DECIMATION
        first = (self.samples + offset) // DECIMATION
        band, self.input_state = sosfilt(IN_BAND, pcm, zi=self.input_state)
        power, self.envelope_state = sosfilt(ENVELOPE, pcm ** 2, zi=self.envelope_state)
        band = band[offset::DECIMATION]
        coarse = self.coarse_tail
        if len(band):
            memory = np.r_[self.history, band]
            delay = np.column_stack([memory[max(LAGS) - lag:max(LAGS) - lag + len(band)] for lag in LAGS])
            self.history = memory[-max(LAGS):]
            level = np.sqrt(np.maximum(power[offset::DECIMATION], 0.))
            phase = (first + np.arange(len(band))) * (2. * np.pi / (.320 * RATE))
            features = np.concatenate((delay, delay * np.sin(phase[:, None]), delay * np.cos(phase[:, None]),
                                       delay * np.clip(level[:, None] / .05, 0., 4.)), axis=1)
            filtered, self.output_state = sosfilt(OUT_BAND, features, axis=0, zi=self.output_state)
            coarse = np.concatenate((coarse, filtered), axis=0)
        positions = self.samples + np.arange(len(pcm))
        left = positions // DECIMATION - first + 1
        fraction = (positions % DECIMATION / DECIMATION)[:, None]
        self.coarse_tail = coarse[-2:]
        self.samples += len(pcm)
        return coarse[left] * (1. - fraction) + coarse[left + 1] * fraction

    def push(self, pcm):
        if self.weights is None:
            raise ValueError("Load fitted correction weights before synthesizing PCM")
        return np.asarray(pcm) + self.basis(pcm) @ self.weights


@dataclass
class Example:
    id: str
    waveform_error: torch.Tensor
    gram: torch.Tensor
    cue_projection: torch.Tensor | None
    full_projection: torch.Tensor
    target_pulse: float | None
    full_pulse: float
    join_gram: torch.Tensor | None = None
    join_stock: torch.Tensor | None = None
    join_centers: tuple[int, ...] = ()
    audio: Path | None = None
    waveform_sha256: str | None = None
    onset_gram: torch.Tensor | None = None


def projection(frames):
    phase = (np.arange(frames) + .5) * (2. * np.pi / 16)
    terms = np.column_stack((np.ones(frames), np.linspace(-1., 1., frames), np.cos(phase), np.sin(phase)))
    return torch.from_numpy(np.linalg.pinv(terms)[-2:])


def spectral_gram(pcm, basis):
    """Encode the exact scoring envelope as a quadratic form of the learned weights."""
    filtered = sosfiltfilt(ANALYSIS, np.column_stack((pcm, basis)), axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(filtered, LEVEL_WIDTH, axis=0)[HOP // 2 - LEVEL_WIDTH // 2::HOP]
    return torch.from_numpy((windows @ windows.transpose(0, 2, 1)) / LEVEL_WIDTH)


def join_gram(pcm, basis, joins):
    filtered = sosfiltfilt(JOIN_ANALYSIS, np.column_stack((pcm, basis)), axis=0)
    near, inner, outer = (round(SAMPLE_RATE * distance) for distance in (.022, .05, .11))
    margin = outer + LEVEL_WIDTH // 2
    available = [join for join in joins if margin <= join < len(pcm) - margin]
    if not available:
        return None
    step = SAMPLE_RATE // 500
    close = np.arange(-near, near + 1, step)
    flank = np.arange(inner, outer, step)
    offsets = np.r_[close, -flank, flank]
    lefts = np.asarray(available)[:, None] + offsets - LEVEL_WIDTH // 2
    windows = np.lib.stride_tricks.sliding_window_view(filtered, LEVEL_WIDTH, axis=0)[lefts]
    return torch.from_numpy((windows @ windows.swapaxes(-1, -2)) / LEVEL_WIDTH)


def low_levels(gram, weights):
    power = (gram @ weights * weights).sum(dim=-1)
    return 10. * power.clamp_min(1e-10).log10()


def join_metrics(levels):
    near = round(.022 * SAMPLE_RATE)
    close_count = 1 + (2 * near) // (SAMPLE_RATE // 500)
    peak = levels[:, :close_count].amax(dim=-1)
    prominence = peak - levels[:, close_count:].quantile(.5, dim=-1)
    return torch.stack((peak, prominence), dim=-1)


def onset_gram(pcm, basis, windows):
    """Keep the original PCM around word starts supported by both recognizers."""
    weight = np.zeros(len(pcm), dtype=np.float64)
    total = 0.
    for start, stop, priority in windows:
        if not (0 <= start < stop <= len(pcm) and np.isfinite(priority) and priority > 0.):
            raise ValueError("An original word onset window is outside the captured PCM")
        power = np.sum(pcm[start:stop] ** 2)
        weight[start:stop] += priority / (power + 1e-5 * (stop - start))
        total += priority
    return torch.from_numpy(basis.T @ (basis * weight[:, None]) / total)


def example(row, base, joins=(), onsets=()):
    pcm = pcm16(Path(row["audio"]), row["waveform_sha256"])
    if len(pcm) != row["samples"] or len(pcm) % HOP:
        raise ValueError("The training audio must preserve the complete native packet clock")
    target_file = base / row["low_residual"]
    if digest(target_file) != row["low_residual_sha256"]:
        raise ValueError("The registered low-frequency target changed")
    teacher = np.load(target_file, allow_pickle=False)
    if teacher.shape != pcm.shape:
        raise ValueError("The target and original sample clocks differ")

    basis = SubbandCorrection().basis(pcm)
    waveform = np.column_stack((-teacher, basis))
    normalized = waveform / (np.sqrt(np.mean(teacher ** 2)) + .003)
    waveform_error = torch.from_numpy(normalized.T @ normalized / len(pcm))
    gram = spectral_gram(pcm, basis)
    stock_db = 10. * gram[:, 0, 0].clamp_min(1e-10).log10()
    reference = envelope(pcm, BAND)[HOP // 2::HOP]
    np.testing.assert_allclose(stock_db.numpy(), reference, atol=2e-5, rtol=0.)
    left, right = row["cue_range_frames"]
    cue_projection, target_pulse = None, None
    if right - left >= 32:
        cue_projection = torch.zeros((2, len(gram)), dtype=torch.float64)
        cue_projection[:, left:right] = projection(right - left)
        target_pulse = max(0., float(2. * (cue_projection @ stock_db).norm()) - PULSE_TARGET_DB)
    full_projection = projection(len(gram))
    local = join_gram(pcm, basis, joins) if joins else None
    baseline = join_metrics(10. * local[..., 0, 0].clamp_min(1e-10).log10()) if local is not None else None
    return Example(row["id"], waveform_error, gram, cue_projection, full_projection, target_pulse,
                   float(2. * (full_projection @ stock_db).norm()), local, baseline, tuple(joins),
                   Path(row["audio"]), row["waveform_sha256"], onset_gram(pcm, basis, onsets) if onsets else None)


def differentiable_loss(parameters, examples, emphasis, join_weight, onset_weight):
    weights = torch.cat((parameters.new_ones(1), parameters))
    waveform, pulse, excess, joins, onsets = [], [], [], [], []
    for take in examples:
        waveform.append(weights @ take.waveform_error @ weights)
        db = low_levels(take.gram, weights)
        if take.cue_projection is not None:
            pulse.append((2. * (take.cue_projection @ db).norm() - take.target_pulse).clamp_min(0.) / PULSE_TARGET_DB)
        excess.append((2. * (take.full_projection @ db).norm() - take.full_pulse).clamp_min(0.) / PULSE_TARGET_DB)
        if take.join_gram is not None:
            updated = join_metrics(low_levels(take.join_gram, weights))
            change = updated - take.join_stock
            median_change = updated.quantile(.5, dim=0) - take.join_stock.quantile(.5, dim=0)
            joins.append((change.clamp_min(0.).mean() + 2. * median_change.clamp_min(0.).mean()) / PULSE_TARGET_DB)
        if take.onset_gram is not None:
            onsets.append((parameters @ take.onset_gram @ parameters).clamp_min(1e-12).sqrt())
    join_loss = torch.stack(joins).mean() if joins else 0.
    onset_loss = torch.stack(onsets).mean() if onsets else 0.
    return (torch.stack(waveform).mean() + emphasis * torch.stack(pulse).mean() + join_weight * join_loss
            + onset_weight * onset_loss + .15 * torch.stack(excess).mean() + .015 * parameters.square().sum())


def measure(takes, weights):
    augmented = torch.from_numpy(np.r_[1., weights])
    zero = torch.zeros_like(augmented)
    zero[0] = 1.
    rows = []
    for take in takes:
        original = low_levels(take.gram, zero)
        updated = low_levels(take.gram, augmented)
        pulse = None if take.cue_projection is None else 2. * (
            (take.cue_projection @ updated).norm() - (take.cue_projection @ original).norm()).item()
        row = {"id": take.id, "cue_delta_db": pulse,
               "full_delta_db": float(2. * (take.full_projection @ updated).norm() - take.full_pulse),
               "waveform_error": float(augmented @ take.waveform_error @ augmented)}
        if take.onset_gram is not None:
            coefficients = augmented[1:]
            row["onset_relative_rms"] = float((coefficients @ take.onset_gram @ coefficients).clamp_min(0.).sqrt())
        if take.join_centers:
            pcm = pcm16(take.audio, take.waveform_sha256)
            changed = SubbandCorrection(weights).push(pcm)
            changed = np.rint(changed * 32768).clip(-32768, 32767) / 32768.
            before, after = (envelope(arm, JOIN_BAND) for arm in (pcm, changed))
            centers, old_prominence = local_prominence(before, take.join_centers)
            if centers:
                _, new_prominence = local_prominence(after, centers)
                half = round(.022 * SAMPLE_RATE)
                row["join_peak_delta_db"] = (median(after[center - half:center + half + 1].max() for center in centers)
                                             - median(before[center - half:center + half + 1].max() for center in centers))
                row["join_prominence_delta_db"] = median(new_prominence) - median(old_prominence)
        rows.append(row)
    pulses = [row["cue_delta_db"] for row in rows if row["cue_delta_db"] is not None]
    local = [row for row in rows if "join_peak_delta_db" in row]
    onsets = [row["onset_relative_rms"] for row in rows if "onset_relative_rms" in row]
    return {"supported_cues": len(pulses), "median_cue_delta_db": median(pulses),
            "median_full_delta_db": median(row["full_delta_db"] for row in rows),
            "full_regressions": sum(row["full_delta_db"] > 3. for row in rows),
            "median_join_peak_delta_db": median(row["join_peak_delta_db"] for row in local) if local else None,
            "median_join_prominence_delta_db": median(row["join_prominence_delta_db"] for row in local) if local else None,
            "mean_onset_relative_rms": mean(onsets) if onsets else None,
            "mean_waveform_error": mean(row["waveform_error"] for row in rows), "rows": rows}


def load_observations(path, pin, target_pin, records):
    if path is None:
        return {}
    receipt = read_pinned(path, pin)
    if receipt["target_summary_sha256"] != target_pin:
        raise ValueError("The observations belong to a different optimizer collection")
    by_id = {row["id"]: row for row in receipt["rows"]}
    if len(receipt["rows"]) != len(records) or set(by_id) != {row["id"] for row in records}:
        raise ValueError("Expected exact observations for all optimizer recordings")
    for row in records:
        observed = by_id[row["id"]]
        if (observed["samples"], observed["waveform_sha256"]) != (row["samples"], row["waveform_sha256"]):
            raise ValueError("The observations must be measured on the original training PCM")
    return by_id


def run(args):
    inventory = read_pinned(args.targets / "summary.json", args.targets_sha256)
    seed = read_pinned(args.seed / "fit.json", args.seed_sha256)
    if seed["target_summary_sha256"] != args.targets_sha256:
        raise ValueError("Use the measured causal baseline for these exact fitting recordings")
    weights_file = args.seed / "residual.safetensors"
    if digest(weights_file) != seed["weights_sha256"]:
        raise ValueError("The registered causal baseline weights changed")
    warm = np.asarray(load_file(weights_file)["weights"], dtype=np.float64)
    SubbandCorrection(warm)
    rows = inventory["rows"]
    if len(rows) != 96 or len({row["id"] for row in rows}) != 96:
        raise ValueError("Use the complete disjoint native fitting and optimizer-validation collection")
    join_rows = load_observations(args.joins, args.joins_sha256, args.targets_sha256, rows)
    onset_rows = load_observations(args.onsets, args.onsets_sha256, args.targets_sha256, rows)
    if onset_rows and (not join_rows or seed.get("selected_join_weight") is None):
        raise ValueError("Word onset training requires the registered joint pulse and join baseline")
    partitions = {partition: [] for partition in ("fit", "validation")}
    for index, row in enumerate(rows, 1):
        joins = join_rows[row["id"]]["joins"] if join_rows else ()
        onsets = onset_rows[row["id"]]["onsets"] if onset_rows else ()
        partitions[row["partition"]].append(example(row, args.targets, joins, onsets))
        print(f"prepared {index}/96", flush=True)
    training, validation = partitions["fit"], partitions["validation"]
    if (len(training), len(validation)) != (78, 18):
        raise ValueError("The optimizer split changed")
    for pool in (training, validation):
        if not any(take.cue_projection is not None for take in pool):
            raise ValueError("Both optimizer partitions need rhythmic cue support")
        if join_rows and not any(take.join_gram is not None for take in pool):
            raise ValueError("Both optimizer partitions need observed native joins")
        if onset_rows and not any(take.onset_gram is not None for take in pool):
            raise ValueError("Both optimizer partitions need jointly measured word onsets")

    baseline = measure(validation, warm)
    attempts, best, selected_weights = [], None, warm
    if onset_rows:
        policies = [(seed["selected_emphasis"], seed["selected_join_weight"], weight) for weight in (.8, 2.4, 5.)]
    elif join_rows:
        policies = [(.90, weight, 0.) for weight in (.65, 1.8, 4.0)]
    else:
        policies = [(weight, 0., 0.) for weight in (.15, .45, .90)]
    for index, (emphasis, join_weight, onset_weight) in enumerate(policies, 1):
        def objective(value):
            parameters = torch.tensor(value, requires_grad=True)
            loss = differentiable_loss(parameters, training, emphasis, join_weight, onset_weight)
            gradient, = torch.autograd.grad(loss, parameters)
            return float(loss.detach()), gradient.detach().numpy()

        fitted = minimize(objective, warm, jac=True, method="L-BFGS-B", options={"maxiter": 48})
        SubbandCorrection(fitted.x)
        result = {"emphasis": emphasis, "join_weight": join_weight, "onset_weight": onset_weight,
                  "updates": fitted.nit, "optimizer_message": str(fitted.message),
                  "training_loss": float(fitted.fun), **measure(validation, fitted.x)}
        attempts.append(result)
        print(f"fit {index}/3 median pulse {result['median_cue_delta_db']:.4f} dB", flush=True)
        join_ok = (not join_rows or (result["median_join_peak_delta_db"] <= 0.
                                    and result["median_join_prominence_delta_db"] <= 0.))
        cue_ok = (result["median_cue_delta_db"] <= -1. if join_rows
                  else result["median_cue_delta_db"] < baseline["median_cue_delta_db"])
        criterion = "mean_onset_relative_rms" if onset_rows else "median_cue_delta_db"
        onset_ok = not onset_rows or result[criterion] < baseline[criterion]
        if (join_ok and cue_ok and onset_ok and result["full_regressions"] == 0
                and (best is None or result[criterion] < best[criterion])):
            best, selected_weights = result, fitted.x

    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "residual.safetensors"
    save_file({"weights": selected_weights}, checkpoint)
    write_json(args.out / "fit.json", {"scope": "Original digital PCM pulse fit with disjoint optimizer validation",
                 "target_summary_sha256": args.targets_sha256, "seed_sha256": args.seed_sha256,
                 "weights_sha256": digest(checkpoint), "registered_fit_cases": len(training),
                 "registered_validation_cases": len(validation), "baseline": baseline, "attempts": attempts,
                 "selected_emphasis": best["emphasis"] if best else None,
                 "selected_join_weight": best["join_weight"] if best else None,
                 "selected_onset_weight": best["onset_weight"] if best else None,
                 "joins_sha256": args.joins_sha256, "onsets_sha256": args.onsets_sha256})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("targets", "seed", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("targets-sha256", "seed-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--joins", type=Path)
    parser.add_argument("--joins-sha256")
    parser.add_argument("--onsets", type=Path)
    parser.add_argument("--onsets-sha256")
    args = parser.parse_args()
    if bool(args.joins) != bool(args.joins_sha256):
        parser.error("Provide both the native join measurements and their digest")
    if bool(args.onsets) != bool(args.onsets_sha256):
        parser.error("Provide both the native onset observations and their digest")
    run(args)
