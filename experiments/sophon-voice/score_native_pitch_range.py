"""Score signed pitch range probes for acoustic movement, words and clone retention."""

from argparse import ArgumentParser
import os
from pathlib import Path
import re
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json
from score_native_pitch_conditioning import measure_probes
from score_shared_talker import WaveformScorer


def sources(args):
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    plan = read_pinned(args.plan, args.plan_sha256)
    if (capture["compensation_sha256"] != args.plan_sha256 or capture["probe_controls"] != plan["arms"]
            or capture["cohort"] != "check" or len(capture["rows"]) != plan["check_cases"]
            or any(not row["optimizer_check"] for row in capture["rows"])):
        raise ValueError("Range scoring requires the entire frozen optimizer screen")
    return capture


def lexical(args, capture):
    labels = read_pinned(args.labels, capture["clocks_sha256"])
    source = {Path(row["directed"]).name: row for row in labels["rows"]}
    scorer = WaveformScorer(args)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    output, transcripts = [], {}
    total = len(capture["rows"]) * len(capture["probe_controls"])
    for case in capture["rows"]:
        name = case["id"]
        registered = source[name]
        if case["arms"]["stock"]["sha256"] != registered["waveform_sha256"]:
            raise ValueError(f"Zero-strength capture differs from the registered stock waveform in {name}")
        text = re.sub(r"</?strong>", "", registered["tagged_text"])
        count = len(re.findall(r"\w+", text))
        for arm, proof in case["arms"].items():
            checksum = proof["sha256"]
            cache_key = checksum, text
            path = args.capture / proof["file"]
            if Path(proof["file"]).name != proof["file"]:
                raise ValueError("Waveform path escapes the registered range capture")
            if cache_key not in transcripts:
                transcripts[cache_key] = scorer.score(path, checksum, text, count, "en",
                                                       case["pcm_samples"] / 24000, timestamps=False)
            elif digest(path) != checksum:
                raise ValueError(f"Cached sound registration differs from {path}")
            output.append({"case": name, "arm": arm, "reference_words": count, **transcripts[cache_key]})
            print(f"progress {len(output)}/{total} range recognition {name}/{arm}", flush=True)
    write_json(args.out / "recognition.json", {"capture_sha256": args.capture_sha256, "plan_sha256": args.plan_sha256,
                                               "voice_sha256": args.voice_sha256, "asr_sha256": args.asr_sha256,
                                               "asr_compute_type": scorer.compute_type, "scorer_sha256": digest(Path(__file__)),
                                               "speaker_model_sha256": args.speaker_model_sha256, "rows": output})


def report(args, capture):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Range acoustic measurement requires explicit CPU scope")
    recognition = read_pinned(args.out / "recognition.json", args.recognition_sha256)
    scores = {(row["case"], row["arm"]): row for row in recognition["rows"]}
    reference = {(row["id"], arm): wave["sha256"] for row in capture["rows"] for arm, wave in row["arms"].items()}
    if (recognition["capture_sha256"] != args.capture_sha256 or recognition["plan_sha256"] != args.plan_sha256
            or len(scores) != len(recognition["rows"])
            or {index: row["waveform_sha256"] for index, row in scores.items()} != reference):
        raise ValueError("Range recognition must cover every exact rendered waveform")
    pitch_ceiling = args.diagnostic_pitch_ceiling_hz or 475
    probes = measure_probes(args, capture, max_pitch_hz=pitch_ceiling)
    lows, by_command = {}, {}
    for row in probes:
        name, arm, pitch = row["case"], row["arm"], row["commanded_semitones"]
        row["word_edit_delta"] = scores[name, arm]["word_edits"] - scores[name, "stock"]["word_edits"]
        row["clone_cosine_delta"] = scores[name, arm]["baked_voice_cosine"] - scores[name, "stock"]["baked_voice_cosine"]
        by_command.setdefault(pitch, []).append(row)
        lows[name, pitch] = row["relative_pitch_delta"]
    groups = {}
    previous = {}
    for sign in (-1, 1):
        positions = [0., *sorted((pitch for pitch in by_command if sign * pitch > 0), key=abs)]
        previous.update({right: left for left, right in zip(positions, positions[1:])})
    for pitch, rows in sorted(by_command.items()):
        known = [row for row in rows if row["relative_pitch_delta"] is not None]
        lower_pitch = previous[pitch]
        transitions = [(row["relative_pitch_delta"], 0. if lower_pitch == 0 else lows[row["case"], lower_pitch])
                       for row in known]
        comparable = [(take, before) for take, before in transitions if before is not None]
        neighbor = [abs(row["neighbor_pitch_delta"]) for row in rows if row["neighbor_pitch_delta"] is not None]
        groups[str(pitch)] = {"registered": len(rows), "scorable": len(known),
                              "correct_direction": sum(row["relative_pitch_delta"] * pitch > 0 for row in known),
                              "median_relative_pitch_delta": median(row["relative_pitch_delta"] for row in known) if known else None,
                              "median_pitch_error": median(abs(row["relative_pitch_delta"] - pitch) for row in known) if known else None,
                              "median_neighbor_pitch_delta_abs": median(neighbor) if neighbor else None,
                              "median_relative_level_delta_abs": median(abs(row["relative_level_delta"]) for row in rows),
                              "transitions_comparable": len(comparable),
                              "transitions_in_direction": sum((take - before) * pitch > 0 for take, before in comparable),
                              "word_edit_delta": sum(row["word_edit_delta"] for row in rows),
                              "median_clone_cosine_delta": median(row["clone_cosine_delta"] for row in rows)}
    filename = "summary.json" if not args.diagnostic_pitch_ceiling_hz else f"pitch-ceiling-{pitch_ceiling:g}.json"
    scope = ("Diagnostic reanalysis of the same sealed range screen with a higher pitch-tracking ceiling"
             if args.diagnostic_pitch_ceiling_hz else "Fixed-frame, stock-timed physical pitch range screen on optimizer scripts")
    write_json(args.out / filename, {"scope": scope, "capture_sha256": args.capture_sha256, "plan_sha256": args.plan_sha256,
                                     "recognition_sha256": args.recognition_sha256, "stock_exact": len(capture["rows"]),
                                     "pitch_ceiling_hz": pitch_ceiling, "scorer_sha256": digest(Path(__file__)),
                                     "commands": groups, "rows": probes})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    recognize = phases.add_parser("recognize")
    acoustics = phases.add_parser("acoustics")
    for phase in (recognize, acoustics):
        for name in ("capture", "plan", "out"):
            phase.add_argument(f"--{name}", required=True, type=Path)
        for name in ("capture-sha256", "plan-sha256"):
            phase.add_argument(f"--{name}", required=True)
    for name in ("labels", "voice", "asr", "speaker-model"):
        recognize.add_argument(f"--{name}", required=True, type=Path)
    for name in ("voice-sha256", "asr-sha256", "speaker-model-sha256"):
        recognize.add_argument(f"--{name}", required=True)
    recognize.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
    acoustics.add_argument("--recognition-sha256", required=True)
    acoustics.add_argument("--workers", default=4, type=int)
    acoustics.add_argument("--diagnostic-pitch-ceiling-hz", type=float)
    args = cli.parse_args()
    ceiling = getattr(args, "diagnostic_pitch_ceiling_hz", None)
    if ceiling is not None and not 475 < ceiling < 12000:
        cli.error("The diagnostic pitch ceiling must be above the normal 475 Hz ceiling and below Nyquist")
    (lexical if args.phase == "recognize" else report)(args, sources(args))
