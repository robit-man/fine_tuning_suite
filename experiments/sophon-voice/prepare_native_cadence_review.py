"""Blind the native cadence and equal-duration control for fitting-panel listening."""

from argparse import ArgumentParser
from pathlib import Path
import wave

from audit_opening_breath import digest, read_pinned, write_json
from voice_parity_review import write_preference_packet


def prepare(args):
    source = read_pinned(args.render, args.render_sha256)
    if not source["rows"] or source["cases"] != len(source["rows"]):
        raise ValueError("Use the complete original native timing comparison")
    if any(path.resolve().is_relative_to(args.out.resolve()) for path in (args.key, args.receipt)):
        raise ValueError("Keep the organizer and source evidence outside the reviewer directory")
    if any(path.exists() for path in (args.out, args.key, args.receipt)):
        raise FileExistsError("Choose new listening packet and evidence paths")
    items, takes = {}, {"phosphor": {}, "reference": {}}
    root = args.render.parent.resolve()
    for row in source["rows"]:
        case = row["id"]
        if case in items or row["style"] != "sadness":
            raise ValueError("Each registered sadness script must appear once")
        arms = row["arms"]
        if (arms["stock"]["sha256"] != arms["zero"]["sha256"]
                or arms["100"]["samples"] != arms["matched-uniform"]["samples"]):
            raise ValueError("The original voice baseline or matched duration changed")
        items[case] = {"family": row["script_sha256"], "slice": row["style"], "text": row["text"],
                       "direction": "Use a subdued, sad cadence and keep every word clear."}
        for role, arm in (("phosphor", "100"), ("reference", "matched-uniform")):
            track = arms[arm]
            path = (root / track["file"]).resolve(strict=True)
            if not path.is_relative_to(root) or digest(path) != track["sha256"]:
                raise ValueError("The original native timing track changed")
            with wave.open(str(path), "rb") as reader:
                if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getnframes()) != (
                        24000, 1, 2, track["samples"]):
                    raise ValueError("Match the original PCM format, gain and sample clock")
            takes[role][case] = {**track, "path": path}
    instruction = ("Play both takes at the same volume. Choose the more natural take and the one that better follows the "
                   "delivery direction. Leave any unclear choice blank. Download your ratings CSV when you finish.")
    packet, rows = write_preference_packet(args.out, items, takes, args.seed, title="Cadence listening review", instructions=instruction)
    write_json(args.key, {"scope": "Exploratory original-level timing review on fitting scripts",
                          "review_id": packet, "route": "native-sadness-fitting-only", "seed": args.seed,
                          "phosphor_model_id": "Causal native timing mask", "reference_model_id": "Length-matched uniform timing",
                          "render_sha256": args.render_sha256, "cases": rows})
    args.key.chmod(0o600)
    for row in rows.values():
        for take in row["audio"].values():
            if digest(args.out / take["file"]) != take["sha256"]:
                raise ValueError("A blinded waveform differs from the original native recording")
    copies = {path.relative_to(args.out).as_posix(): digest(path) for path in sorted(args.out.rglob("*")) if path.is_file()}
    write_json(args.receipt, {"pairs": len(rows), "render_sha256": args.render_sha256, "files": copies})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "out", "key", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
