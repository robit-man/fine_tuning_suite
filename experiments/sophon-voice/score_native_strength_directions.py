"""Compare two equal-magnitude Talker directions on the same original speech anchors."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_opening_breath import digest, read_pinned, write_json
from calibrate_native_delivery_strength import (
    capture_index, report_group, score_waveforms, training_reference_features,
)


def comparison_index(args, registration, calibration):
    paired, native_settings, all_captures = {}, None, {}
    for direction, fit in registration["conditions"].items():
        path = Path(fit["path"])
        summary = read_pinned(path, fit["sha256"])
        condition_sha = summary["best"]["condition_sha256"]
        if digest(path.with_name("conditions.safetensors")) != condition_sha:
            raise ValueError(f"Condition artifact changed for {direction}")
        sources = {**calibration["sources"], "fit": fit, "conditions": {"sha256": condition_sha}}
        view = {**calibration, "arms": ["stock", *registration["strengths"]]}
        with TemporaryDirectory(prefix=".direction-index-", dir=args.out.parent) as scratch:
            index = Path(scratch)
            for style in calibration["panels"]:
                directory = index / style
                directory.mkdir()
                (directory / "stock").symlink_to((args.stock / style / "stock").resolve(strict=True))
                for arm in registration["strengths"]:
                    (directory / arm).symlink_to((args.capture / style / direction / arm).resolve(strict=True))
            records, settings, captures = capture_index(view, index, sources, args.voice_sha256)
            if native_settings is not None and settings != native_settings:
                raise ValueError("The two condition directions used different native Talker settings")
            native_settings = settings
            all_captures[direction] = captures
            for record in records:
                arms = record.pop("arms")
                for take in arms.values():
                    take["waveform"] = take["waveform"].resolve(strict=True)
                item = paired.setdefault(record["id"], {**record, "arms": {"stock": arms["stock"]}})
                if (any(item[field] != value for field, value in record.items())
                        or item["arms"]["stock"] != arms["stock"]):
                    raise ValueError(f"The direction captures disagree on the registered case {record['id']}")
                item["arms"].update({f"{direction}-{strength}": arms[strength] for strength in registration["strengths"]})
    count = 1 + len(registration["conditions"]) * len(registration["strengths"])
    if not paired or any(len(item["arms"]) != count for item in paired.values()):
        raise ValueError("The equal-magnitude comparison is missing registered waveforms")
    return list(paired.values()), native_settings, all_captures


def score(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    calibration = read_pinned(args.calibration, registration["calibration_sha256"])
    if registration["panels"] != calibration["panels"] or registration["seed"] != calibration["seed"]:
        raise ValueError("The direction comparison differs from the original calibration inputs")
    scale, truth = training_reference_features(calibration)
    records, settings, captures = comparison_index(args, registration, calibration)
    result = score_waveforms(args, registration, records, settings, captures, scale, truth)
    rows = result["rows"]
    summary = {}
    for direction in registration["conditions"]:
        schedule = ("stock", *(f"{direction}-{strength}" for strength in registration["strengths"]))
        summary[direction] = report_group(rows, [schedule] * len(rows))
    return {**result, "magnitudes": registration["magnitudes"], "direction_results": summary}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "calibration", "capture", "stock", "asr", "voice", "speaker-model", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration", "asr", "voice", "speaker-model"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.set_defaults(asr_device="cpu")
    args = cli.parse_args()
    write_json(args.out, score(args))
