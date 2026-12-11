"""Collect the release scorer's word timestamps on training-only native speech."""

from argparse import ArgumentParser
import re
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from score_shared_talker import WaveformScorer


def capture(args):
    broad = read_pinned(args.broad_clocks, args.broad_clocks_sha256)
    marked = read_pinned(args.marked_clocks, args.marked_clocks_sha256)
    ordinary = read_pinned(args.ordinary / "summary.json", broad["capture_sha256"])
    evaluation = read_pinned(args.independent, args.independent_sha256)
    panel = read_pinned(args.independent.parent / "panel.json", evaluation["panel_sha256"])
    excluded = {tuple(words(re.sub(r"</?strong>", "", text))) for _, _, text in panel}
    if ordinary["completed"] != ordinary["replay_exact"] or evaluation["training_clock_sha256"] != args.marked_clocks_sha256:
        raise ValueError("Timestamp capture requires the registered training-only receipts and the independent exclusion panel")
    recordings = []
    for row in ordinary["rows"]:
        recordings.append(("ordinary", row["id"], args.ordinary / f"{row['id']}.wav", row["tagged_text"],
                           row["replay_samples"], row["waveform_sha256"]))
    for row in marked["rows"]:
        path = Path(row["directed"])
        if path.is_absolute() or len(path.parts) != 2 or ".." in path.parts:
            raise ValueError("Marked training speech must stay under its native capture root")
        recordings.append(("marked", row["directed"], (args.marked_root / path).with_suffix(".wav"),
                           row["tagged_text"], row["pcm_samples"], row["waveform_sha256"]))
    if len({(role, name) for role, name, *_ in recordings}) != len(recordings):
        raise ValueError("The pinned training utterances contain a duplicate identity")
    scorer = WaveformScorer(args)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for index, (role, name, path, text, samples, checksum) in enumerate(recordings, 1):
        reference = re.sub(r"</?strong>", "", text)
        if tuple(words(reference)) in excluded:
            raise ValueError(f"Timestamp training material overlaps the held-out word panel at {name}")
        count = len(re.findall(r"\w+", reference.casefold()))
        timed = scorer.score(path, checksum, reference, count, "en", samples / 24000, timestamps=True)
        rows.append({"role": role, "id": name, **timed})
        print(f"progress {index}/{len(recordings)} timestamp {role}/{name}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Release Whisper timestamps for training-only original native waveforms",
                                           "broad_clock_sha256": args.broad_clocks_sha256, "marked_clock_sha256": args.marked_clocks_sha256,
                                           "independent_exclusion_sha256": args.independent_sha256, "asr_sha256": args.asr_sha256,
                                           "voice_sha256": args.voice_sha256, "compute_type": scorer.compute_type,
                                           "scorer_sha256": digest(Path(__file__).with_name("score_shared_talker.py")), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("broad-clocks", "marked-clocks", "ordinary", "marked-root", "independent", "asr", "voice", "speaker-model", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("broad-clocks", "marked-clocks", "independent", "asr", "voice", "speaker-model"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
    capture(cli.parse_args())
