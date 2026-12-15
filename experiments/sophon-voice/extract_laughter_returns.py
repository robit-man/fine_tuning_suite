"""Extract original ICSI headset intervals with publisher labels and preserve fold identity."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from register_laughter_returns import blocked, overlap_index


def validate(rows):
    folds, seen, clips, pairs = {}, set(), defaultdict(list), defaultdict(list)
    for r in rows:
        a, b = r["source_interval_s"]
        start, end = r["gap_s"]
        j = r["following"]
        speech = r["speech"]
        text = tuple(words(r["annotation"]))
        if (
            not 0 < j < len(speech)
            or not 0 <= a < start < end < b
            or [speech[j - 1]["interval_s"][1], speech[j]["interval_s"][0]]
            != r["gap_s"]
            or r["split"] not in {"train", "heldout", "validation"}
            or text in seen
            or not text
            or Path(r["id"]).name != r["id"]
            or blocked((a, b), overlap_index(clips[r["meeting"]]))
        ):
            raise ValueError("Invalid or repeated context")
        for key in ("meeting", "speaker", "track_sha256"):
            if folds.setdefault((key, r[key]), r["split"]) != r["split"]:
                raise ValueError("Fold crossover")
        seen.add(text)
        clips[r["meeting"]].append((a, b))
        pairs[r["pair"]].append(r)
    if not pairs or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated recording")
    for key, group in pairs.items():
        if (
            len(group) != 2
            or {r["label"] for r in group} != {"laughter", "plain"}
            or len({(r["track_sha256"], r["speaker"]) for r in group}) != 1
            or not any(
                r["id"] == key == r["event_id"] and r["label"] == "laughter"
                for r in group
            )
        ):
            raise ValueError("Unpaired recording")


def run(args):
    rows = read_pinned(args.plan, args.plan_sha256)["rows"]
    validate(rows)
    args.out.mkdir(mode=0o700)
    results = []
    checked = {}
    for r in rows:
        track = (args.base / r["track"]).resolve(strict=True)
        if not track.is_relative_to(args.base.resolve()):
            raise ValueError("Outside registered tracks")
        if track not in checked:
            checked[track] = digest(track)
        if checked[track] != r["track_sha256"]:
            raise ValueError("Changed source")
        start, stop = [round(t * 16000) for t in r["source_interval_s"]]
        gap = [round(t * 16000) - start for t in r["gap_s"]]
        with wave.open(str(track), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
                16000,
                1,
                2,
            ) or stop > f.getnframes():
                raise ValueError("Expected complete mono 16 kHz headset audio")
            f.setpos(start)
            pcm = f.readframes(stop - start)
        if len(pcm) != 2 * (stop - start):
            raise ValueError("Truncated audio")
        target = args.out / (r["id"] + ".wav")
        with wave.open(str(target), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(pcm)
        results.append(
            dict(
                **r,
                file=target.name,
                sha256=digest(target),
                gap_samples=gap,
                marker_timing="interval"
                if r["event_interval_s"]
                else "bracket"
                if r["event_id"]
                else "none",
            )
        )
        print(f"{len(results)}/{len(rows)} {target.name}", flush=True)
    write_json(
        args.out / "labels.json",
        dict(
            rows=results,
            plan_sha256=args.plan_sha256,
            code_sha256=digest(Path(__file__)),
            tracks=len(checked),
            counts=dict(Counter(r["marker_timing"] for r in results)),
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "base", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
