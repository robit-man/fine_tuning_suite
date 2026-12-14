"""Decode every sealed native Whisper comparison take with a pinned independent recognizer."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import torch
from nemo.collections.asr.models import ASRModel

from audit_opening_breath import digest, read_pinned, write_json
from score_native_whisper_transfer import FIT_ARMS, GUARD_ARMS
from training_suite.evals.transcription import word_error_counts


def comparison_rows(args, root):
    if not args.prompted:
        decision = read_pinned(root / "pilot-decision.json", args.comparison_sha256)
        arms = GUARD_ARMS if args.compare_guards else FIT_ARMS
        levels = ("stock", *(f"{arm}-{strength}" for arm in arms for strength in ("half", "unit")))
        return levels, decision["rows"], decision["cases"], decision["audio_tracks"]
    decision = read_pinned(root / "prompted-decision.json", args.comparison_sha256)
    rendered = read_pinned(root / "rendered.json", decision["render_sha256"])
    levels = tuple(decision["totals"])
    native = {row["id"]: row["arms"] for row in rendered["rows"]}
    rows = []
    for case in decision["rows"]:
        key = case["id"]
        for level, scored in case["arms"].items():
            original = native[key][level]
            if any(scored[name] != original[name] for name in ("sha256", "file")):
                raise ValueError(f"Prompted score lost the original waveform for {key}/{level}")
            rows.append({"id": f"{key}-{level}", "case": key, "level": level, "text": case["text"], "words": case["words"],
                         "sha256": original["sha256"], "file": original["file"],
                         "ctc_edits": scored["edits"]["ctc"], "whisper_edits": scored["edits"]["whisper"]})
    return levels, rows, decision["prompts"], len(native) * len(levels)


def recognize(args):
    root = args.run.resolve(strict=True)
    if torch.cuda.is_available() or digest(args.model) != args.model_sha256:
        raise ValueError("Use the pinned third recognizer with CUDA disabled")
    levels, rows, planned_cases, planned_tracks = comparison_rows(args, root)
    rows = sorted(rows, key=lambda row: (row["case"], row["level"]))
    cases = defaultdict(set)
    for row in rows:
        if row["level"] in cases[row["case"]]:
            raise ValueError(f"Repeated waveform arm for {row['case']}")
        cases[row["case"]].add(row["level"])
    if (len(rows) != planned_tracks or len(cases) != planned_cases
            or any(takes != set(levels) for takes in cases.values())):
        raise ValueError("The independent recognizer requires all strengths for every case")

    torch.set_num_threads(3)
    model = ASRModel.restore_from(str(args.model), map_location="cpu").eval()
    resampled = args.out / "resampled"
    resampled.mkdir(mode=0o700)
    results = []
    with (args.out / "progress.jsonl").open("x") as progress, torch.inference_mode():
        for index in range(0, len(rows), 4):
            batch = rows[index:index + 4]
            paths = []
            for row in batch:
                source = (root / row["file"]).resolve(strict=True)
                if not source.is_relative_to(root) or digest(source) != row["sha256"]:
                    raise ValueError(f"Changed original waveform for {row['id']}")
                path = resampled / f"{row['id']}.wav"
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
                                "-ar", "16000", "-ac", "1", str(path)], check=True)
                paths.append(path)
            transcripts = model.transcribe([str(path) for path in paths], batch_size=1, verbose=False)
            for row, prediction, path in zip(batch, transcripts, paths, strict=True):
                text = prediction if isinstance(prediction, str) else prediction.text
                result = {key: row[key] for key in ("id", "case", "level", "words", "sha256", "ctc_edits", "whisper_edits")}
                errors, words = word_error_counts(row["text"], text)
                if words != row["words"]:
                    raise ValueError(f"Word denominator changed for {row['id']}")
                result.update(reference=row["text"], transcript=text, resampled_sha256=digest(path), parakeet_edits=errors)
                results.append(result)
                progress.write(json.dumps(result) + "\n")
                progress.flush()
    write_json(args.out / "word-attribution.json", {
        "scope": "Independent Parakeet diagnostic on all sealed native WAVs. The registered word decision uses CTC and Whisper.",
        "comparison_sha256": args.comparison_sha256, "checkpoint_sha256": args.model_sha256,
        "cases": len(cases), "tracks": len(results),
        "edits": {level: {metric: sum(row[metric] for row in results if row["level"] == level)
                          for metric in ("words", "ctc_edits", "whisper_edits", "parakeet_edits")} for level in levels},
        "rows": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("run", "out", "model"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("comparison", "model"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cohort = cli.add_mutually_exclusive_group()
    cohort.add_argument("--compare-guards", action="store_true")
    cohort.add_argument("--prompted", action="store_true", help="Use the pinned native prompted comparison")
    recognize(cli.parse_args())
