"""Blind matched whisper checkpoint renders for independent listening."""

from argparse import ArgumentParser
from pathlib import Path
import wave

from audit_opening_breath import digest, read_pinned, write_json
from voice_parity_review import write_preference_packet


STRENGTHS = {
    "half": "Read in a gentle whisper and keep each word clear.",
    "unit": "Read in a strongly whispered voice and keep each word clear.",
}


def inventory(rows, recording_root, *, prefix=None):
    recordings = {}
    recording_root = recording_root.resolve(strict=True)
    for row in rows:
        level = row["arm"] if prefix is None else row["level"].removeprefix(prefix + "-")
        if level not in STRENGTHS:
            continue
        key = row["case"], level
        audio = (recording_root / row["file"]).resolve(strict=True)
        if key in recordings or not audio.is_relative_to(recording_root) or digest(audio) != row["sha256"]:
            raise ValueError(f"Replay did not supply a unique pinned recording for {key}")
        with wave.open(str(audio), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                    1, 2, 24000, row["samples"]):
                raise ValueError(f"Replay changed the original PCM format or sample count for {key}")
        recordings[key] = {**row, "path": audio}
    return recordings


def prepare(args):
    if args.key.resolve().is_relative_to(args.out.resolve()) or args.receipt.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("Keep the organizer key and source receipt outside the reviewer directory")
    if args.out.exists() or args.key.exists() or args.receipt.exists():
        raise FileExistsError("Choose new paths for the review packet, key and receipt")

    pins = {}
    reference_label, candidate_label = "Previous guarded whisper fit", "Expanded whisper fit"
    if args.prompted:
        source, checksum = args.prompted
        source = Path(source)
        rendered = read_pinned(source, checksum)
        registration = read_pinned(source.parent / "registration.json", rendered["registration_sha256"])
        if registration["cohort"] != "independent" or len(rendered["rows"]) != len(registration["cases"]):
            raise ValueError("Use the complete independent prompted comparison")

        def prompted_profile(profile):
            rows = [{"case": row["id"], "arm": level, "text": row["text"],
                     "source_audio_sha256": row["arms"]["stock"]["sha256"], **row["arms"][f"{profile}_{track}"]}
                    for row in rendered["rows"] for level, track in (("half", "half"), ("unit", "full"))]
            return inventory(rows, source.parent)

        projection = "candidate_lock_sha256" in registration
        candidate_profile = "projected_norm" if projection else "student"
        if projection and rendered.get("projection_registration_sha256") != registration["candidate_lock_sha256"]:
            raise ValueError("Use the frozen supplemental candidate for blind review")
        base, candidate = (prompted_profile(profile) for profile in ("existing", candidate_profile))
        expected_cases = len(registration["cases"])
        pins.update(prompted_render=checksum, registration=rendered["registration_sha256"])
        scope = "Blinded comparison of two whisper controls on independent prompted scripts"
        reference_label = "Existing spectral whisper"
        candidate_label = "Norm-matched whisper projection" if projection else "Distilled whisper correction"
    elif args.held:
        source, checksum = args.held
        comparison = read_pinned(Path(source), checksum)
        base = inventory(comparison["rows"], Path(source).parent, prefix="previous")
        candidate = inventory(comparison["rows"], Path(source).parent, prefix="expanded")
        expected_cases = comparison["cases"]
        pins["held_comparison"] = checksum
        scope = "Blind checkpoint comparison on the fresh held whisper panel"
    else:
        baseline = read_pinned(Path(args.previous[0]), args.previous[1])
        expanded = read_pinned(Path(args.expanded[0]), args.expanded[1])
        base = inventory(baseline["rows"], Path(args.previous[2]))
        candidate = inventory(expanded["rows"], Path(args.expanded[2]))
        if baseline["cases"] != expanded["cases"]:
            raise ValueError("Both opened development receipts must cover the same case count")
        expected_cases = expanded["cases"]
        pins.update(previous=args.previous[1], expanded=args.expanded[1])
        scope = "Blind checkpoint comparison on the opened whisper development panel"

    if not expected_cases or base.keys() != candidate.keys() or len(base) != 2 * expected_cases:
        raise ValueError("Every case must have both matched strengths in both checkpoints")
    items, takes = {}, {"phosphor": {}, "reference": {}}
    for (case, level), previous in base.items():
        current = candidate[case, level]
        if any(previous[key] != current[key] for key in ("text", "samples", "source_audio_sha256")):
            raise ValueError(f"The two checkpoints must share the text, neutral anchor and duration for {case}")
        identity = f"{case}-{level}"
        items[identity] = {"family": case, "slice": level, "direction": STRENGTHS[level], "text": current["text"]}
        takes["phosphor"][identity] = current
        takes["reference"][identity] = previous

    review_id, rows = write_preference_packet(args.out, items, takes, args.seed, title="Whisper strength listening review")
    write_json(args.key, {"scope": scope, "review_id": review_id, "route": "guarded-native-whisper",
                          "reference_model_id": reference_label, "phosphor_model_id": candidate_label,
                          "source_sha256": pins, "seed": args.seed, "cases": rows})
    args.key.chmod(0o600)
    for row in rows.values():
        for take in row["audio"].values():
            if digest(args.out / take["file"]) != take["sha256"]:
                raise ValueError("A blinded clip differs from its original recording")
    assets = {str(path.relative_to(args.out)): digest(path) for path in sorted(args.out.rglob("*")) if path.is_file()}
    write_json(args.receipt, {"scope": scope, "source_sha256": pins, "pairs": len(rows), "files": assets})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prompted", nargs=2, metavar=("RENDERED", "SHA256"))
    parser.add_argument("--held", nargs=2, metavar=("COMPARISON", "SHA256"))
    parser.add_argument("--previous", nargs=3, metavar=("DECISION", "SHA256", "AUDIO_DIRECTORY"))
    parser.add_argument("--expanded", nargs=3, metavar=("DECISION", "SHA256", "AUDIO_DIRECTORY"))
    for name in ("out", "key", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if (sum(bool(source) for source in (args.prompted, args.held, args.previous)) != 1
            or bool(args.previous) != bool(args.expanded)):
        parser.error("provide one independent prompted comparison, one held comparison, or both development decisions")
    prepare(args)
