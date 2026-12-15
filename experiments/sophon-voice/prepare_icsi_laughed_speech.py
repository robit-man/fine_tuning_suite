"""Extract publisher-linked speech-laugh segments and clean same-headset controls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_ami_terminal_cues import NITE_ID, clock
from register_laughter_returns import blocked, overlap_index
from stage_icsi_breath_targets import read_link


RATE = 16000
LAUGH_COMMENT = re.compile(
    r"(?:(?:last (?:(?:two|three|four|five) )?words?|all) )?"
    r"(?:spoken )?while (?:slightly )?laughing"
)
LAST_COUNT = {
    "word": 1,
    "two words": 2,
    "three words": 3,
    "four words": 4,
    "five words": 5,
}
LEXICAL_CODES = {"W", "TRUNCW", "SYL", "LETTER", "PROPN"}


def comment_scope(description, count):
    """Only an enumerated or explicitly whole-utterance comment supervises words."""
    if not LAUGH_COMMENT.fullmatch(description):
        return None
    if description.startswith("all "):
        return list(range(count))
    if description.startswith("last "):
        key = (
            description.removeprefix("last ").split(" while")[0].removesuffix(" spoken")
        )
        n = LAST_COUNT.get(key)
        if n is not None and n <= count:
            return list(range(count - n, count))
    return None


def linked_segments(archive, stem, nodes):
    names = set(archive.namelist())
    name = f"ICSI/Segments/{stem}.segs.xml"
    if name not in names:
        return
    positions = {node.get(NITE_ID): index for index, node in enumerate(nodes)}
    for segment in ET.fromstring(archive.read(name)).findall("segment"):
        links = [
            link
            for child in segment
            if (link := read_link(child, f"{stem}.words.xml", positions)) is not None
        ]
        if len(links) == 1 and clock(segment):
            yield segment, list(links[0])


def clip_candidates(archive, stem, nodes, identity, track, overlap, counts):
    speaker, channel = identity
    for segment, indices in linked_segments(archive, stem, nodes):
        seq = [nodes[i] for i in indices]
        comments = [x for x in seq if x.tag == "comment"]
        laugh = [
            x
            for x in comments
            if LAUGH_COMMENT.fullmatch(x.get("description", "").lower())
        ]
        lexical = [
            x
            for x in seq
            if x.tag == "w" and x.get("c") in LEXICAL_CODES and words(x.text or "")
        ]
        label = "speech_laugh" if laugh else "unmarked"
        if len(laugh) > 1 or (comments and not laugh) or len(lexical) < 2:
            counts[label + "_ambiguous_or_short"] += 1
            continue
        times = [clock(x) for x in lexical]
        if not all(times):
            counts[label + "_incomplete_word_clock"] += 1
            continue
        start, end = times[0][0], times[-1][1]
        if not 0.55 <= end - start <= 8:
            counts[label + "_duration"] += 1
            continue
        if len({x.get(NITE_ID) for x in lexical}) != len(lexical) or any(
            nxt[0] < earlier[0] or nxt[1] < earlier[1]
            for earlier, nxt in zip(times, times[1:])
        ):
            counts[label + "_clock_order"] += 1
            continue
        interval = (start, end)
        if blocked(interval, overlap):
            counts[label + "_overlap_or_reserved"] += 1
            continue
        if any(x.tag == "vocalsound" for x in seq) and not laugh:
            counts[label + "_marked_event"] += 1
            continue
        if segment.get("participant") != speaker or channel != track["channel"]:
            counts[label + "_speaker_disagreement"] += 1
            continue
        source_words = [
            dict(id=x.get(NITE_ID), text=x.text, interval_s=t)
            for x, t in zip(lexical, times, strict=True)
        ]
        sentence = " ".join(x["text"] for x in source_words)
        description = laugh[0].get("description").lower() if laugh else None
        # A last-word qualifier refers to the preceding words, so require that the
        # comment follows every candidate word in the publisher-linked segment.
        targets = comment_scope(description, len(source_words)) if description else None
        if (
            targets is not None
            and description.startswith("last ")
            and seq.index(laugh[0]) < seq.index(lexical[-1])
        ):
            targets = None
        counts[label + "_eligible"] += 1
        yield dict(
            id=laugh[0].get(NITE_ID) if laugh else segment.get(NITE_ID),
            segment=segment.get(NITE_ID),
            speaker=speaker,
            channel=channel,
            meeting=track["meeting"],
            track_sha256=track["sha256"],
            track=track["path"],
            source_url=track["url"],
            source_interval_s=interval,
            words=source_words,
            text=sentence,
            comment=description,
            label=label,
            word_scope=targets,
        )


def pair(records, reserved, cap):
    """Hold the physical source constant and pair the closest available duration."""
    used = defaultdict(list)
    seen = set(reserved)
    groups = defaultdict(list)
    choices = []
    for row in records:
        groups[(row["meeting"], row["speaker"], row["track"])].append(row)
        if row["label"] == "speech_laugh":
            choices.append(row)
    count = Counter()

    def valid(row):
        return tuple(words(row["text"])) not in seen and not blocked(
            row["source_interval_s"], overlap_index(used[row["meeting"]])
        )

    for laugh in sorted(
        choices, key=lambda row: (row["word_scope"] is None, row["id"])
    ):
        if count[laugh["speaker"]] >= cap or not valid(laugh):
            continue
        key = (laugh["meeting"], laugh["speaker"], laugh["track"])
        bounds = laugh["source_interval_s"]
        plain = min(
            (
                r
                for r in groups[key]
                if r["label"] == "unmarked"
                and valid(r)
                and words(r["text"]) != words(laugh["text"])
                and not blocked(r["source_interval_s"], overlap_index([bounds]))
            ),
            key=lambda r: (
                abs(len(r["words"]) - len(laugh["words"])),
                abs(
                    (r["source_interval_s"][1] - r["source_interval_s"][0])
                    - (bounds[1] - bounds[0])
                ),
                r["id"],
            ),
            default=None,
        )
        if plain is not None:
            count[laugh["speaker"]] += 1
            for row in (laugh, plain):
                used[row["meeting"]].append(row["source_interval_s"])
                seen.add(tuple(words(row["text"])))
                yield dict(**row, pair=laugh["id"])


def materialize(rows, base, out):
    checked = {}
    for row in rows:
        path = (base / row["track"]).resolve(strict=True)
        if not path.is_relative_to(base.resolve()):
            raise ValueError("Unexpected headset path")
        if path not in checked:
            checked[path] = digest(path)
        if checked[path] != row["track_sha256"]:
            raise ValueError("Changed original headset")
        start, end = [round(v * RATE) for v in row["source_interval_s"]]
        key = row["id"]
        if not re.fullmatch(r"[A-Za-z0-9.,_-]+", key):
            raise ValueError("Unexpected source ID")
        path_out = out / f"{key}.wav"
        with wave.open(str(path), "rb") as source:
            if source.getparams()[:3] != (1, 2, RATE) or end > source.getnframes():
                raise ValueError("Expected complete 16 kHz headset audio")
            source.setpos(start)
            pcm = source.readframes(end - start)
        with wave.open(str(path_out), "wb") as destination:
            destination.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            destination.writeframes(pcm)
        yield dict(
            **row,
            file=f"audio/{path_out.name}",
            sha256=digest(path_out),
            samples=end - start,
            source_samples=[start, end],
        )


def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    root = Path(p["source"])
    split = read_pinned(root / "split.json", p["split"])
    inventory = read_pinned(root / "headset-inventory.json", p["inventory"])
    prior = read_pinned(root.parent / "timing.json", p["timing"])
    returns = read_pinned(Path(p["returns"]), p["returns_sha256"])
    listening = read_pinned(Path(p["listening"]), p["listening_sha256"])
    archive_path = root / "ICSI_core_NXT.zip"
    if digest(archive_path) != p["archive"]:
        raise ValueError("Changed publisher source")
    tags = {}
    protected_text = set()
    forbidden = set(prior["held_out_speakers"])
    reserved_meetings = set()
    for take in listening["clips"]:
        if take["source"].startswith("ICSI Meeting Corpus"):
            reserved_meetings.add(take["source_recording_key"])
            forbidden.add(take["speaker_id"])
    used = defaultdict(list)
    for row in prior["rows"]:
        used[row["meeting"]].append(tuple(v / RATE for v in row["source_samples"]))
        protected_text.add(tuple(words(row["text_verbatim"])))
    for row in returns["rows"]:
        used[row["meeting"]].append(row["source_interval_s"])
        protected_text.add(tuple(words(row["annotation"])))
    for group in ("train", "calibration"):
        info = split["splits"][group]
        tags[group] = dict(
            meetings=sorted(set(info["meetings"]) - reserved_meetings),
            speakers=set(info["speakers"]) - forbidden,
        )
    tracks = {(r["meeting"], r["channel"]): r for r in inventory["tracks"]}
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    counts = defaultdict(Counter)
    rows = []
    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for group, items in tags.items():
            records = []
            for meeting in items["meetings"]:
                stems = sorted(
                    Path(name).name.removesuffix(".words.xml")
                    for name in names
                    if name.startswith(f"ICSI/Words/{meeting}.")
                    and name.endswith(".words.xml")
                )
                streams = {
                    stem: list(
                        ET.fromstring(archive.read(f"ICSI/Words/{stem}.words.xml"))
                    )
                    for stem in stems
                }
                for stem, stream in streams.items():
                    da = f"ICSI/DialogueActs/{stem}.dialogue-acts.xml"
                    if da not in names:
                        continue
                    identities = {
                        (e.get("participant"), e.get("channel"))
                        for e in ET.fromstring(archive.read(da)).findall("dialogueact")
                        if clock(e)
                    }
                    if len(identities) != 1:
                        continue
                    (identity,) = identities
                    speaker, channel = identity
                    track = tracks.get((meeting, channel))
                    if speaker not in items["speakers"] or track is None:
                        continue
                    other = [
                        t
                        for key, seq in streams.items()
                        if key != stem
                        for e in seq
                        if (e.tag == "vocalsound" or e.tag == "w") and (t := clock(e))
                    ]
                    records.extend(
                        clip_candidates(
                            archive,
                            stem,
                            stream,
                            identity,
                            track,
                            overlap_index(other + used[meeting]),
                            counts[group],
                        )
                    )
                print(group, meeting, len(records), flush=True)
            chosen = list(pair(records, protected_text, p["max_per_speaker"]))
            protected_text.update(tuple(words(row["text"])) for row in chosen)
            materialized = materialize(chosen, Path(p["audio"]), audio)
            rows.extend(dict(**row, split=group) for row in materialized)
    write_json(
        args.out / "manifest.json",
        dict(
            plan_sha256=args.plan_sha256,
            source_url="https://groups.inf.ed.ac.uk/ami/icsi/download/",
            source_license="CC BY 4.0",
            counts=counts,
            scope="Publisher comments bind to lexical segments. Only explicit word scopes can be assigned word labels. Test speakers excluded.",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
