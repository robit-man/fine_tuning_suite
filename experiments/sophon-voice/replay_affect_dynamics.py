"""Replay bounded causal level dynamics on original fixed-clock Talker PCM."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from capture_fixed_effort_mels import load_fit
from fit_emitted_pause_boundary import HOP, PEAK_LIMIT_DB, RMS_LIMIT_DB, read_pcm
from search_native_effort import BASELINE
from training_suite.training.sophon_voice.latent_targets import _wav


HISTORY = 20
MIN_ACTIVE_BLOCKS = 6
MAX_GAIN_DB = 3.
AXIS = "within_word_level_log_ratio"
CANDIDATE = "dynamics"


def level_gain(pcm, profile, strength):
    """Apply decisions from completed PCM blocks to the following block only."""
    if pcm.ndim != 1 or pcm.dtype != np.int16 or not 0 <= strength <= 1.5:
        raise ValueError("Dynamics require original 24 kHz mono PCM16 and a registered strength")
    if strength == 0. or not len(pcm):
        return pcm, 0
    blocks = np.pad(pcm, (0, (-len(pcm)) % HOP)).astype(np.float64).reshape(-1, HOP)
    powers = (blocks / 32768.) ** 2
    level = 10. * np.log10(np.maximum(np.mean(powers, axis=1), 1e-12))
    peak = 10. * np.log10(np.maximum(np.max(powers, axis=1), 1e-12))
    quiet = (level <= RMS_LIMIT_DB) & (peak <= PEAK_LIMIT_DB)
    controls = np.zeros_like(level)
    for index, value in enumerate(level[:-1]):
        left = max(0, index + 1 - HISTORY)
        window = level[left:index + 1][~quiet[left:index + 1]]
        if len(window) < MIN_ACTIVE_BLOCKS or quiet[index]:
            continue
        low, center, high = np.quantile(window, [.1, .5, .9])
        spread = high - low
        if spread < .5:
            continue
        change = profile["offset"] + profile["slope"] * (np.log(spread) - profile["neutral_center_log_db"])
        change = np.clip(change, -profile["max_target_magnitude"], profile["max_target_magnitude"])
        controls[index + 1] = np.clip(np.expm1(strength * change) * (value - center), -MAX_GAIN_DB, MAX_GAIN_DB)
    previous = np.r_[0., controls[:-1]]
    mix = .5 - .5 * np.cos(np.pi * (np.arange(HOP) + 1.) / HOP)
    gain_db = previous[:, None] + (controls - previous)[:, None] * mix
    source = blocks.ravel()[:len(pcm)]
    magnitude = np.abs(source) * np.power(10., gain_db.ravel()[:len(pcm)] / 20.)
    # Limiting uses the same source-relative knee as the local PCM loudness control.
    source_abs = np.abs(source)
    ceiling = np.maximum(source_abs, np.where(source < 0., 32767., 32766.))
    knee = np.maximum(source_abs, .90 * ceiling)
    limited = magnitude > knee
    headroom = ceiling[limited] - knee[limited]
    magnitude[limited] = knee[limited] + headroom * np.tanh((magnitude[limited] - knee[limited]) / np.maximum(headroom, 1.))
    return np.rint(np.copysign(magnitude, source)).astype("<i2"), int(limited.sum())


def replay(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Output dynamics replay requires explicit CPU scope")
    models = read_pinned(args.fit, args.fit_sha256)
    derived = read_pinned(args.dynamics, models["dynamics_sha256"])
    plan, source, captures, _ = load_fit(args.parent, args.anchors / "fit-evidence.json", args.parent_sha256)
    if derived["registration_sha256"] != args.registration_sha256 or models["pairs"] != len(plan["cases"]):
        raise ValueError("Retain the human read registration and exact native fitting panel")
    profiles = {style: controls[AXIS]["model"] for style, controls in models["styles"].items()
                if controls[AXIS]["passed"] is True and all(row["passed"] is True for row in controls[AXIS]["folds"].values())}
    if not profiles:
        raise ValueError("No within-word dynamics profile passed the original omitted reader checks")
    selected = [row for row in plan["cases"] if row["style"] in profiles]
    args.out.mkdir(mode=0o700)
    render = args.out / "render"
    render.mkdir(mode=0o700)
    origin = args.parent / "plan/render"
    stored, new_rows, cases = {}, [], []

    def archived(ident):
        if ident in stored:
            return
        take = captures[ident]
        filename = f"{ident}.wav"
        if digest(origin / filename) != take["waveform_sha256"] or not take["native_replay_exact"]:
            raise ValueError("The dynamics trial requires exact original Talker audio")
        os.link(origin / filename, render / filename)
        stored[ident] = take

    for number, case in enumerate(selected, 1):
        original = case["stock"]
        for ident in (original, *case["arms"][BASELINE].values()):
            archived(ident)
        stock = stored[original]
        if plan["trials"][original]["condition_sha256"] is not None:
            raise ValueError("Dynamics controls must start from the original unconditioned speech")
        pcm = read_pcm(render / f"{original}.wav")
        zero = f"dynamics-zero-{original}"
        if not (render / f"{zero}.wav").exists():
            os.link(render / f"{original}.wav", render / f"{zero}.wav")
            new_rows.append({**stock, "id": zero, "fixed_stock": original, "limited_samples": 0})
        arms = {}
        for grade in plan["strengths"]:
            ident = f"dynamics-{case['style']}-{original}-{grade}"
            result, limited = level_gain(pcm, profiles[case["style"]], grade / 100.)
            repeat, repeat_limited = level_gain(pcm, profiles[case["style"]], grade / 100.)
            if len(result) != stock["replay_samples"] or not np.array_equal(result, repeat) or limited != repeat_limited:
                raise RuntimeError("The dynamics replay changed the frozen PCM clock or repetition")
            file = render / f"{ident}.wav"
            _wav(file, result.tobytes())
            checksum = digest(file)
            new_rows.append({**stock, "id": ident, "fixed_stock": original, "waveform_sha256": checksum,
                             "replay_sha256": checksum, "pcm_sha256": sha256(result.tobytes()).hexdigest(), "limited_samples": limited})
            arms[str(grade)] = ident
        cases.append({**case, "zero": zero, "arms": {BASELINE: case["arms"][BASELINE], CANDIDATE: arms}})
        print(f"Affect dynamics replay {number}/{len(selected)} {case['id']}", flush=True)
    rows = [*stored.values(), *new_rows]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("A dynamics waveform identity was used twice")
    write_json(render / "summary.json", {"planned": len(rows), "completed": len(rows), "replay_exact": len(rows), "rows": rows})
    write_json(args.out / "search.json", {"scope": "Within-word dynamics control on exact Talker PCM",
                                         "fit_sha256": args.fit_sha256, "voice_sha256": source["voice_sha256"],
                                         "styles": list(profiles), "dynamics_profiles": profiles, "strengths": plan["strengths"],
                                         "optimizer_validation_audio_opened": False, "proposals": [BASELINE, CANDIDATE],
                                         "cases": cases, "trials": {row["id"]: {"waveform_sha256": row["waveform_sha256"]} for row in rows}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "dynamics", "parent", "anchors", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit", "registration", "parent"):
        parser.add_argument(f"--{name}-sha256", required=True)
    replay(parser.parse_args())
