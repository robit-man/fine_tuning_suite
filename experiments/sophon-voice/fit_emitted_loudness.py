"""Calibrate output gain on optimizer speech and prepare an exact held probe."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from statistics import median
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from emitted_loudness import apply_gain
from training_suite.sophon_speech import SAMPLE_RATE
from training_suite.training.sophon_voice.latent_targets import _wav


def pcm(path, checksum, samples):
    if digest(path) != checksum:
        raise ValueError(f"Original waveform changed: {path}")
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                1, 2, SAMPLE_RATE, samples):
            raise ValueError(f"Unexpected original PCM geometry: {path}")
        return stream.readframes(samples)


def input_wave(capture, case, arm):
    entry = case["arms"][arm]
    if Path(entry["file"]).name != entry["file"]:
        raise ValueError("Waveform escaped its registered capture")
    path = capture / entry["file"]
    return path, pcm(path, entry["sha256"], case["pcm_samples"])


def relative_power(raw, spans, focus):
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    squares, samples = [0., 0.], [0, 0]
    for index, (start, stop) in enumerate(spans):
        begin, end = round(start * SAMPLE_RATE), round(stop * SAMPLE_RATE)
        if not 0 <= begin < end <= len(audio):
            raise ValueError("A registered word interval escaped its original waveform")
        part = audio[begin:end]
        group = int(index in focus)
        squares[group] += float(part @ part)
        samples[group] += len(part)
    if not all(samples):
        raise ValueError("Both target and surrounding words must have samples")
    db = [10 * np.log10(max(1e-12, power / count)) for power, count in zip(squares, samples, strict=True)]
    return float(db[1] - db[0])


def window(case):
    return case["spans"][case["focus"][0]][0], case["spans"][case["focus"][-1]][1]


def validate(capture, labels, held, fold):
    rows = {}
    for case in capture["rows"]:
        name = case["id"]
        label = labels[name]
        if (name in rows or label["word_clocks"]["directed"] != case["spans"] or label["target_indices"] != case["focus"]
                or label["pcm_samples"] != case["pcm_samples"] or label["waveform_sha256"] != case["arms"]["stock"]["sha256"]
                or (label["script_sha256"] in held) != (fold == "check")
                or case["optimizer_check"] != (fold == "check")):
            raise ValueError(f"Original case registration does not match its script split or waveform for {name}")
        rows[name] = case
    expected = {name for name, label in labels.items() if (label["script_sha256"] in held) == (fold == "check")}
    if expected != set(rows):
        raise ValueError(f"The complete original {fold} group is required")


def compensation(stock, pitched, case, limit):
    original = relative_power(stock, case["spans"], case["focus"])
    baseline = relative_power(pitched, case["spans"], case["focus"])
    if baseline == original:
        return 0., 0.
    left, right = -limit, limit
    for _ in range(16):
        mid = (left + right) / 2
        changed, _ = apply_gain(pitched, window(case), mid)
        probe = relative_power(changed, case["spans"], case["focus"])
        if probe < original:
            left = mid
        else:
            right = mid
    return (left + right) / 2, baseline - original


def run(args):
    fit = read_pinned(args.fit / "summary.json", args.fit_sha256)
    check = read_pinned(args.check / "summary.json", args.check_sha256)
    labels = read_pinned(args.labels, fit["clocks_sha256"])
    split = read_pinned(args.split, fit["split_sha256"])
    calibrator = read_pinned(args.calibration, check["compensation_sha256"])
    fields = ("audit_sha256", "clocks_sha256", "mel_filter_sha256", "mel_pitch_source_sha256", "split_sha256")
    if (fit["cohort"] != "fit" or check["cohort"] != "check" or any(fit[key] != check[key] for key in fields)
            or split["clocks_sha256"] != fit["clocks_sha256"] or calibrator["selected_mode"] != "mel"
            or fit["probe_controls"]["mel-down"] != [0., -3.] or fit["probe_controls"]["mel-up"] != [0., 3.]
            or check["probe_controls"] != calibrator["arms"] or not 3 <= args.limit_db <= 12):
        raise ValueError("Output gain requires the frozen original mel-pitch fit and complete reserved checks")
    indexed = {Path(row["directed"]).name: row for row in labels["rows"]}
    if len(indexed) != len(labels["rows"]):
        raise ValueError("Original loudness cases must have unique short IDs")
    held = set(split["optimizer_check_scripts"])
    validate(fit, indexed, held, "fit")

    learned = {"down": [], "up": []}
    total = len(fit["rows"]) + len(check["rows"]) * (len(check["probe_controls"]) + 6)
    for index, case in enumerate(fit["rows"], 1):
        _, stock = input_wave(args.fit, case, "stock")
        for sign in learned:
            _, pitched = input_wave(args.fit, case, f"mel-{sign}")
            gain, drift = compensation(stock, pitched, case, args.limit_db)
            learned[sign].append({"case": case["id"], "required_gain_db": gain, "uncompensated_level_delta_db": drift,
                                  "near_limit": abs(gain) >= args.limit_db - .001})
        print(f"progress {index}/{total} fit emitted loudness {case['id']}", flush=True)
    gains = {sign: median(row["required_gain_db"] for row in rows) for sign, rows in learned.items()}
    arms = {**check["probe_controls"], "pcm-down-3": [-3., 0.], "pcm-up-3": [3., 0.],
            "pcm-down-limit": [-args.limit_db, 0.], "pcm-up-limit": [args.limit_db, 0.],
            "pcm-pitch-down": [gains["down"], -3.], "pcm-pitch-up": [gains["up"], 3.]}
    plan = {"scope": "Original held word clocks with a trained post-vocoder level command",
            "fit_sha256": args.fit_sha256, "held_sha256": args.check_sha256,
            "compensation_fit_sha256": check["compensation_sha256"], "clocks_sha256": fit["clocks_sha256"],
            "split_sha256": fit["split_sha256"], "actuator_sha256": digest(Path(__file__).with_name("emitted_loudness.py")),
            "level_limit_db": args.limit_db, "fit_rows": len(fit["rows"]), "check_cases": len(check["rows"]),
            "arms": arms, "learned_gain_db": gains, "training_observations": learned}
    args.out.mkdir(mode=0o700)
    plan_path = args.out / "plan.json"
    write_json(plan_path, plan)

    validate(check, indexed, held, "check")
    output = args.out / "capture"
    output.mkdir(mode=0o700)
    rows, changed = [], len(fit["rows"])
    for case in check["rows"]:
        registered = {arm: input_wave(args.check, case, arm) for arm in case["arms"]}
        takes = {}
        for arm, (gain, pitch) in arms.items():
            parent = arm if arm in registered else ("mel-down" if pitch < 0 else "mel-up" if pitch > 0 else "stock")
            source, original = registered[parent]
            path = output / f"{case['id']}-{arm}.wav"
            limited = 0
            if arm in registered:
                copyfile(source, path)
            else:
                changed_pcm, limited = apply_gain(original, window(case), gain)
                first, end = (2 * round(seconds * SAMPLE_RATE) for seconds in window(case))
                if len(changed_pcm) != len(original) or changed_pcm[:first] != original[:first] or changed_pcm[end:] != original[end:]:
                    raise RuntimeError("Output loudness changed samples outside its word or moved the clock")
                _wav(path, changed_pcm)
            takes[arm] = {"file": path.name, "sha256": digest(path), "source_arm": parent,
                          "source_sha256": case["arms"][parent]["sha256"], "limited_samples": limited}
            if arm in registered and takes[arm]["sha256"] != case["arms"][arm]["sha256"]:
                raise RuntimeError("Original acoustic anchor changed while materializing the held panel")
            changed += 1
            print(f"progress {changed}/{total} emitted loudness probe {case['id']}/{arm}", flush=True)
        rows.append(case | {"arms": takes})
    write_json(output / "summary.json", {"scope": plan["scope"], "cohort": "check",
                                          "clocks_sha256": check["clocks_sha256"], "split_sha256": check["split_sha256"],
                                          "compensation_sha256": digest(plan_path), "probe_controls": arms, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("fit", "check", "labels", "split", "calibration", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("fit-sha256", "check-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--limit-db", type=float, default=6.)
    run(cli.parse_args())
