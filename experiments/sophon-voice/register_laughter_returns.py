"""Find disjoint conversational laughs with speech on either side and matched plain gaps."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_ami_terminal_cues import HEADSETS, NITE_ID, clock, lexical, speaker_splits


def blocked(interval, others):
    start, end = interval
    starts, prefix = others
    i = bisect_left(starts, end)
    return i > 0 and prefix[i - 1] > start


def overlap_index(intervals):
    ordered = sorted(map(tuple, intervals))
    return [lo for lo, _ in ordered], list(accumulate((hi for _, hi in ordered), max))


def adjacent(entries, index, direction):
    """Word context extending at most four words on either side of a gap."""
    out = []
    while 0 <= index < len(entries) and len(out) < 4:
        node, interval = entries[index]
        if not lexical(node) or not interval:
            break
        if out:
            prior = out[-1]["interval_s"]
            pause = interval[0] - prior[1] if direction > 0 else prior[0] - interval[1]
            if not 0 <= pause <= 0.45:
                break
        out.append(
            {"word": node.text, "word_id": node.attrib[NITE_ID], "interval_s": interval}
        )
        index += direction
    return out if direction > 0 else out[::-1]


def candidates(name, person, tracks, previous, counts, local=None):
    speaker = person.attrib["global_name"]
    agent = person.attrib["nxt_agent"]
    channel = person.attrib["channel"]
    if local is None and (
        not re.fullmatch(r"[A-Z]{2}\d+[a-z]?", name) or not channel.isdigit()
    ):
        raise ValueError("Invalid source channel")
    track = local["path"] if local else f"{name}.Headset-{channel}.wav"
    others = overlap_index(
        [
            interval
            for s, items in tracks.items()
            if s != agent
            for _, interval in items
            if interval
        ]
        + previous
    )
    entries = tracks[agent]
    for i, (node, times) in enumerate(entries):
        laugh = node.tag == "vocalsound" and node.get("type") == "laugh"
        if not laugh and not lexical(node):
            continue
        center = i + int(laugh)
        if not i or center >= len(entries):
            continue
        a, lo = entries[i - 1]
        b, hi = entries[center]
        label = "laughter" if laugh else "plain"
        if not (lo and hi and lexical(a) and lexical(b)):
            counts[label + "_missing_context"] += 1
            continue
        if local:
            if not 0.16 <= hi[0] - lo[1] <= 2.0 or (
                laugh and times and not lo[1] <= times[0] < times[1] <= hi[0]
            ):
                counts[label + "_outside_bracket"] += 1
                continue
        elif laugh:
            if (
                not times
                or not 0.12 <= times[1] - times[0] <= 3
                or not 0 <= times[0] - lo[1] <= 0.7
                or not 0 <= hi[0] - times[1] <= 0.7
            ):
                counts["unclear_laugh_clock"] += 1
                continue
        elif not 0.14 <= hi[0] - lo[1] <= 1.2:
            continue
        left = adjacent(entries, i - 1, -1)
        right = adjacent(entries, center, 1)
        # Require the adjacent words and pause to be free of simultaneous activity.
        while len(left) > 1 and blocked((left[0]["interval_s"][0], lo[1]), others):
            left.pop(0)
        while len(right) > 1 and blocked((hi[0], right[-1]["interval_s"][1]), others):
            right.pop()
        span = [left[0]["interval_s"][0], right[-1]["interval_s"][1]]
        if (
            blocked(span, others)
            or len(left) + len(right) < 4
            or lo[1] - lo[0] < 0.06
            or hi[1] - hi[0] < 0.06
            or not 0.85 <= span[1] - span[0] <= 10
        ):
            counts[label + "_overlap_or_short"] += 1
            continue
        key = node.attrib[NITE_ID]
        if not re.fullmatch(r"[A-Za-z0-9.,_-]+", key):
            raise ValueError("Invalid source ID")
        counts[label + "_eligible"] += 1
        yield dict(
            id=key,
            track=track,
            meeting=name,
            speaker=speaker,
            source_url=local["url"] if local else f"{HEADSETS}/{name}/audio/{track}",
            track_sha256=local["sha256"] if local else None,
            source_interval_s=span,
            annotation=" ".join(w["word"] for w in left + right),
            speech=left + right,
            following=len(left),
            label=label,
            event_id=key if laugh else None,
            event_interval_s=times if laugh else None,
            gap_s=[lo[1], hi[0]],
        )


def select(records, banned, cap=6):
    selected = []
    used = defaultdict(list)
    seen = set(banned)

    def allowed(row):
        return tuple(words(row["annotation"])) not in seen and not blocked(
            row["source_interval_s"], overlap_index(used[row["meeting"]])
        )

    for split in ["heldout", "validation", "train"]:
        per_speaker = Counter()
        plain = defaultdict(list)
        for row in records[split]:
            if row["label"] == "plain":
                plain[row["track"]].append(row)
        for laugh in sorted(
            (r for r in records[split] if r["label"] == "laughter"),
            key=lambda r: (-len(r["speech"]), r["id"]),
        ):
            if per_speaker[laugh["speaker"]] >= cap or not allowed(laugh):
                continue

            def distance(row):
                return (
                    abs(row["following"] - laugh["following"])
                    + abs(
                        (len(row["speech"]) - row["following"])
                        - (len(laugh["speech"]) - laugh["following"])
                    ),
                    abs(
                        (row["gap_s"][1] - row["gap_s"][0])
                        - (laugh["gap_s"][1] - laugh["gap_s"][0])
                    ),
                    row["id"],
                )

            matched = min(
                (
                    r
                    for r in plain[laugh["track"]]
                    if allowed(r)
                    and words(r["annotation"]) != words(laugh["annotation"])
                    and not blocked(
                        r["source_interval_s"],
                        overlap_index([laugh["source_interval_s"]]),
                    )
                ),
                key=distance,
                default=None,
            )
            if matched is None:
                continue
            per_speaker[laugh["speaker"]] += 1
            for row in (laugh, matched):
                seen.add(tuple(words(row["annotation"])))
                used[row["meeting"]].append(row["source_interval_s"])
                selected.append(dict(**row, split=split, pair=laugh["id"]))
    return selected


def icsi(args, p, banned):
    root = Path(p["corpus"])
    src = root / "source"
    prior = read_pinned(root / "timing.json", p["timing"])
    inventory = read_pinned(src / "headset-inventory.json", p["inventory"])
    index = read_pinned(src / "annotation-index.json", inventory["annotations_sha256"])
    layout = read_pinned(src / "split.json", p["split"])
    reserved = {
        r["speaker"]
        for r in read_pinned(src / "previous-clock-holdout.json", p["reserve"])[
            "review"
        ]
    }
    if (
        digest(src / "ICSI_core_NXT.zip") != index["archive_sha256"]
        or layout["annotation_index_sha256"] != inventory["annotations_sha256"]
        or reserved != set(prior["held_out_speakers"])
    ):
        raise ValueError("Different ICSI source or protected cohort")
    meetings, speakers = {}, {}
    for fold, values in layout["splits"].items():
        label = {"calibration": "validation", "test": "heldout", "train": "train"}[fold]
        for keys, table in [("meetings", meetings), ("speakers", speakers)]:
            for key in values[keys]:
                if key in table:
                    raise ValueError("ICSI folds overlap")
                table[key] = label
    previous = defaultdict(list)
    for row in prior["rows"]:
        previous[row["meeting"]].append(tuple(i / 16000 for i in row["source_samples"]))
        banned.add(tuple(words(row["text_verbatim"])))
    tracks = {(r["meeting"], r["channel"]): r for r in inventory["tracks"]}
    if len(tracks) != len(inventory["tracks"]):
        raise ValueError("Ambiguous headset channel")
    items = defaultdict(list)
    counts = defaultdict(Counter)
    with ZipFile(src / "ICSI_core_NXT.zip") as z:
        for i, (meeting, fold) in enumerate(meetings.items(), 1):
            streams, people = {}, {}
            for member in sorted(z.namelist()):
                if not member.startswith(
                    f"ICSI/Words/{meeting}."
                ) or not member.endswith(".words.xml"):
                    continue
                agent = Path(member).name.split(".")[1]
                sequence = []
                for node in ET.fromstring(z.read(member)):
                    if node.tag == "vocalsound":
                        node.set("type", node.get("description", ""))
                    if lexical(node) or node.tag in {"vocalsound", "nonvocalsound"}:
                        sequence.append((node, clock(node)))
                streams[agent] = sequence
                if (
                    f"ICSI/DialogueActs/{meeting}.{agent}.dialogue-acts.xml"
                    not in z.namelist()
                ):
                    counts[fold]["unmapped"] += 1
                    continue
                acts = ET.fromstring(
                    z.read(f"ICSI/DialogueActs/{meeting}.{agent}.dialogue-acts.xml")
                )
                links = {
                    (a.get("participant"), a.get("channel"))
                    for a in acts.findall("dialogueact")
                    if clock(a)
                }
                if len(links) != 1:
                    continue
                speaker, channel = next(iter(links))
                if (
                    speakers.get(speaker) == fold
                    and speaker not in reserved
                    and (meeting, channel) in tracks
                ):
                    people[agent] = ET.Element(
                        "speaker", global_name=speaker, nxt_agent=agent, channel=channel
                    )
            for person in people.values():
                track = tracks[meeting, person.get("channel")]
                items[fold].extend(
                    candidates(
                        meeting, person, streams, previous[meeting], counts[fold], track
                    )
                )
            print(f"{i}/{len(meetings)} {meeting}", flush=True)
    rows = select(items, banned, cap=20)
    result = {
        fold: dict(
            pairs=sum(r["split"] == fold and r["label"] == "laughter" for r in rows),
            speakers=len({r["speaker"] for r in rows if r["split"] == fold}),
        )
        for fold in sorted(items)
    }
    print(dict(counts), result, flush=True)
    write_json(
        args.out,
        dict(
            plan_sha256=args.plan_sha256,
            source_sha256=digest(Path(__file__)),
            scope="Publisher speech brackets for laugh markers. Weak labels only. Plain means no annotated intervening event.",
            selected=result,
            counts=counts,
            rows=rows,
        ),
    )


def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    old = read_pinned(Path(p["terminal"]), p["terminal_sha256"])
    archive = Path(p["annotations"])
    excluded = Path(p["exclude"])
    if (
        digest(archive) != old["annotations_sha256"]
        or digest(excluded) != old["excluded_text_sha256"]
    ):
        raise ValueError("AMI archive or exclusions changed")
    banned = {tuple(words(line)) for line in excluded.read_text().splitlines()}
    previous = defaultdict(list)
    for row in old["rows"]:
        previous[row["meeting"]].append(row["source_interval_s"])
        banned.add(tuple(words(row["annotation"])))
    for src, pin in p["panels"]:
        for row in read_pinned(Path(src), pin)["rows"]:
            banned.add(tuple(words(row["text"])))
    counts = defaultdict(Counter)
    items = defaultdict(list)
    if "icsi" in p:
        return icsi(args, p["icsi"], banned)
    with ZipFile(archive) as z:
        meetings = ET.fromstring(z.read("corpusResources/meetings.xml")).findall(
            "meeting"
        )
        split = speaker_splits(meetings)
        for i, m in enumerate(
            [m for m in meetings if m.get("observation") in split], 1
        ):
            name = m.attrib["observation"]
            people = m.findall("speaker")
            tracks = {}
            for s in people:
                agent = s.attrib["nxt_agent"]
                member = f"words/{name}.{agent}.words.xml"
                if member not in z.namelist():
                    break
                nodes = ET.fromstring(z.read(member))
                tracks[agent] = [
                    (n, clock(n)) for n in nodes if lexical(n) or n.tag == "vocalsound"
                ]
            else:
                for person in people:
                    items[split[name]].extend(
                        candidates(
                            name, person, tracks, previous[name], counts[split[name]]
                        )
                    )
            print(f"{i}/{len(split)} {name}", flush=True)
    print(dict(counts), flush=True)
    rows = select(items, banned)
    if not rows:
        print("No eligible AMI pairs", flush=True)
    total = {
        fold: dict(
            pairs=sum(r["split"] == fold and r["label"] == "laughter" for r in rows),
            speakers=len({r["speaker"] for r in rows if r["split"] == fold}),
        )
        for fold in split.values()
    }
    print(total, flush=True)
    write_json(
        args.out,
        dict(
            plan_sha256=args.plan_sha256,
            source_sha256=digest(Path(__file__)),
            counts=counts,
            selected=total,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
