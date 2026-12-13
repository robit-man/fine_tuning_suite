"""Register and retrieve human phrase endings from the time-aligned AMI manual release."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, pairwise
from math import isfinite
from pathlib import Path
import re
from statistics import median
import struct
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from audit_opening_breath import digest, read_pinned, words, write_json
from stage_icsi_breath_targets import NITE_ID, read_link


ANNOTATIONS = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
HEADSETS = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
CUES = {"laugh": "laughter", "sigh": "sigh", "sighs": "sigh", "fatigued sigh": "sigh"}
GUARD_BEFORE_S = .08
GUARD_AFTER_S = .30


def clock(node, start="starttime", end="endtime"):
    try:
        a, b = float(node.attrib[start]), float(node.attrib[end])
    except (KeyError, ValueError):
        return None
    return (a, b) if isfinite(a) and isfinite(b) and 0 <= a < b else None


def speaker_splits(meetings):
    groups = []
    for meeting in meetings:
        name = meeting.attrib["observation"]
        session = re.sub(r"(?<=\d)[a-z]$", "", name)
        speakers = {node.attrib["global_name"] for node in meeting.findall("speaker")}
        fold = {"training": "train", "development": "validation"}.get(meeting.get("seen_type"))
        if meeting.get("visibility") == "unseen":
            fold = "heldout"
        joined = {"speakers": speakers, "sessions": {session}, "meetings": {name}, "folds": {fold}}
        for group in groups[:]:
            if speakers & group["speakers"] or session in group["sessions"]:
                groups.remove(group)
                for key in joined:
                    joined[key].update(group[key])
                speakers = joined["speakers"]
        groups.append(joined)
    # Keep the publisher split and reject connected components that cross it.
    return {name: next(iter(group["folds"])) for group in groups
            if len(group["folds"]) == 1 and None not in group["folds"] for name in group["meetings"]}


def lexical(node):
    return node.tag == "w" and node.get("punc") != "true" and words(node.text or "")


def track_candidates(archive, meeting, speaker, tracks, counts):
    name, agent = meeting.attrib["observation"], speaker.attrib["nxt_agent"]
    name_prefix = f"{name}.{agent}"
    word_file = f"{name_prefix}.words.xml"
    nodes = tracks[agent]
    positions = {node.attrib[NITE_ID]: k for k, node in enumerate(nodes)}
    other_activity = sorted(interval for key, track in tracks.items() if key != agent for node in track
                            if (lexical(node) or node.tag == "vocalsound") and (interval := clock(node)))
    other_starts, other_ends = zip(*other_activity) if other_activity else ((), ())
    latest_end = list(accumulate(other_ends, max))
    same_activity = {index: interval for index, node in enumerate(nodes)
                     if (lexical(node) or node.tag == "vocalsound") and (interval := clock(node))}
    for seg in ET.fromstring(archive.read(f"segments/{name_prefix}.segments.xml")).findall("segment"):
        links = [link for child in seg if (link := read_link(child, word_file, positions)) is not None]
        if len(links) != 1:
            counts["missing_segment_link"] += 1
            continue
        link = links[0]
        speech = [(k, nodes[k], clock(nodes[k])) for k in link if lexical(nodes[k])]
        events = [(k, nodes[k]) for k in link if nodes[k].tag == "vocalsound"]
        labels = [CUES.get(node.get("type")) for _, node in events]
        if events and (len(events) != 1 or labels[0] is None):
            counts["other_or_multiple_events"] += 1
            continue
        if len(speech) < 3 or any(t is None for _, _, t in speech):
            counts["missing_complete_lexical_sequence"] += 1
            continue
        if any(a[2][1] > b[2][0] for a, b in pairwise(speech)):
            counts["overlapping_lexical_clocks"] += 1
            continue
        first, last = speech[0][2][0], speech[-1][2][1]
        cue = clock(events[0][1]) if events else None
        label = labels[0] if events else "plain"
        if events and (cue is None or events[0][0] <= speech[-1][0]
                       or not 0 <= cue[0] - last <= .7 or not .12 <= cue[1] - cue[0] <= 3):
            counts[f"{label}_without_clear_terminal_interval"] += 1
            continue
        start, stop = first - GUARD_BEFORE_S, (cue[1] if cue else last) + GUARD_AFTER_S
        if start < 0 or not 1 <= stop - start <= 10:
            counts["outside_duration_range"] += 1
            continue
        # Use adjacent annotation entries on the source channel to keep neighboring phrases out.
        previous = next((same_activity[k] for k in range(link.start - 1, -1, -1) if k in same_activity), None)
        following = next((same_activity[k] for k in range(link.stop, len(nodes)) if k in same_activity), None)
        other_index = bisect_left(other_starts, stop)
        if ((previous and previous[1] > start) or (following and following[0] < stop)
                or (other_index and latest_end[other_index - 1] > start)):
            counts[f"{label}_adjacent_activity"] += 1
            continue
        if (seg.get("channel") != speaker.get("channel")
                or not re.fullmatch(r"[A-Z]{2}\d+[a-z]?", name) or not speaker.attrib["channel"].isdigit()):
            counts["source_channel_mismatch"] += 1
            continue
        track = f"{name}.Headset-{speaker.attrib['channel']}.wav"
        counts[f"{label}_eligible"] += 1
        yield {"id": seg.attrib[NITE_ID], "track": track, "meeting": name, "speaker": speaker.attrib["global_name"],
               "source_url": f"{HEADSETS}/{name}/audio/{track}", "source_interval_s": [start, stop],
               "speech": [{"word": node.text, "word_id": node.attrib[NITE_ID], "interval_s": timings}
                          for _, node, timings in speech],
               "annotation": " ".join(node.text for _, node, _ in speech),
               "label": label, "event_id": events[0][1].attrib[NITE_ID] if events else None,
               "event_interval_s": cue}


def choose_pairs(candidates, quota, excluded):
    selected = []
    for fold in ("heldout", "validation", "train"):
        tracks = defaultdict(list)
        for row in candidates[fold, "plain"]:
            tracks[row["track"]].append(row)
        for event in ("sigh", "laughter"):
            per_speaker = Counter()
            # Keep the rarer label first and give earlier picks to distinct speakers.
            by_speaker = defaultdict(list)
            for row in candidates[fold, event]:
                by_speaker[row["speaker"]].append(row)
            pending = sorted((index, row["id"], row) for rows in by_speaker.values() for index, row in enumerate(rows))
            for _, _, row in pending:
                text = tuple(words(row["annotation"]))
                if text in excluded or per_speaker[row["speaker"]] >= 3:
                    continue
                match = min((item for item in tracks[row["track"]]
                             if tuple(words(item["annotation"])) not in excluded | {text}),
                            key=lambda item: abs(len(item["speech"]) - len(row["speech"])),
                            default=None)
                if match is None:
                    continue
                selected.extend((row | {"pair": row["id"], "split": fold},
                                 match | {"pair": row["id"], "split": fold}))
                excluded.update((text, tuple(words(match["annotation"]))))
                per_speaker[row["speaker"]] += 1
                if per_speaker.total() == quota:
                    break
    return selected


def register(args):
    if digest(args.annotations) != args.annotations_sha256:
        raise ValueError("AMI manual archive digest mismatch")
    counts = defaultdict(Counter)
    candidates = defaultdict(list)
    with ZipFile(args.annotations) as archive:
        members = set(archive.namelist())
        meetings = ET.fromstring(archive.read("corpusResources/meetings.xml")).findall("meeting")
        splits = speaker_splits(meetings)
        for meeting in meetings:
            name = meeting.attrib["observation"]
            if name not in splits:
                counts["excluded"]["outside_disjoint_publisher_folds"] += 1
                continue
            fold = splits[name]
            speakers = meeting.findall("speaker")
            words_members = {s.attrib["nxt_agent"]: f"words/{name}.{s.attrib['nxt_agent']}.words.xml" for s in speakers}
            if not set(words_members.values()) <= members:
                counts[fold]["missing_meeting_transcripts"] += 1
                continue
            tracks = {agent: list(ET.fromstring(archive.read(member))) for agent, member in words_members.items()}
            for speaker in speakers:
                if f"segments/{name}.{speaker.attrib['nxt_agent']}.segments.xml" not in members:
                    counts[fold]["missing_track_segments"] += 1
                    continue
                for row in track_candidates(archive, meeting, speaker, tracks, counts[fold]):
                    candidates[fold, row["label"]].append(row)
    excluded = {tuple(words(line)) for line in args.exclude_text.read_text().splitlines()} if args.exclude_text else set()
    rows = choose_pairs(candidates, args.per_event, excluded)
    write_json(args.out, {"source": ANNOTATIONS, "annotations_sha256": args.annotations_sha256,
                          "excluded_text_sha256": digest(args.exclude_text) if args.exclude_text else None,
                          "scope": "AMI manual intervals and original headset clips for contextual review",
                          "meetings_by_fold": dict(Counter(splits.values())), "screening": counts,
                          "selected": {fold: dict(Counter(r["label"] for r in rows if r["split"] == fold))
                                       for fold in ("train", "validation", "heldout")}, "rows": rows})


def read_range(url, start, stop, version=None):
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    if version:
        headers["If-Range"] = version
    request = Request(url, headers=headers)
    for delay in (.75, 2.0, None):
        try:
            response = urlopen(request, timeout=20)
        except (URLError, TimeoutError) as exc:
            if delay is None or (isinstance(exc, HTTPError) and exc.code not in (429, 502, 503, 504)):
                raise
            sleep(delay)
        else:
            break
    with response:
        content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        etag = response.headers.get("ETag")
        if (response.status != 206 or not content_range or tuple(map(int, content_range.groups()[:2])) != (start, stop - 1)
                or not etag or etag.startswith("W/") or (version and version != etag)):
            raise ValueError("publisher response did not preserve the requested byte range and source ETag")
        data = response.read(stop - start + 1)
        if len(data) != stop - start:
            raise ValueError("incomplete publisher PCM range")
    return data, etag, int(content_range[3])


def pcm_format(header, total):
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("expected RIFF/WAVE publisher audio")
    rate = None
    channels = 0
    offset = 12
    while offset + 8 <= len(header):
        chunk, size = struct.unpack_from("<4sI", header, offset)
        offset += 8
        if chunk == b"fmt " and size >= 16 and offset + 16 <= len(header):
            encoding, channels, rate, _, alignment, bits = struct.unpack_from("<HHIIHH", header, offset)
            if encoding != 1 or channels not in (1, 2) or alignment != 2 * channels or bits != 16 or rate <= 0:
                raise ValueError("expected mono or stereo PCM16 headset audio")
        if chunk == b"data" and rate and size % (2 * channels) == 0 and offset + size <= total:
            return offset, rate, channels, size // (2 * channels)
        offset += size + (size % 2)
    raise ValueError("publisher header did not contain the expected PCM data")


def capture(args):
    if bool(args.capture) != bool(args.capture_sha256):
        raise ValueError("capture retry requires a previous receipt and its digest")
    if args.capture:
        registered = captured_rows(args)
    else:
        source = read_pinned(args.plan, args.plan_sha256)
        registered = [(row, None) for row in source["rows"]]
    args.out.mkdir(mode=0o700)
    metadata = {}
    attempted = []
    for row, prior in registered:
        if prior and prior["status"] == "success":
            previous_file = args.capture.parent / prior["wav"]
            if digest(previous_file) != prior["sha256"]:
                raise ValueError(f"the original publisher PCM changed for {row['id']}")
            (args.out / previous_file.name).hardlink_to(previous_file)
            attempted.append(prior)
            continue
        url = row["source_url"]
        try:
            if url not in metadata:
                header, version, total = read_range(url, 0, 4096)
                metadata[url] = (version, total, pcm_format(header, total), sha256(header).hexdigest())
            version, size, (offset, rate, channels, frames), header_digest = metadata[url]
            start, stop = (round(t * rate) for t in row["source_interval_s"])
            if not 0 <= start < stop <= frames:
                raise ValueError("speech interval exceeds source recording")
            pcm, _, total = read_range(url, offset + 2 * channels * start, offset + 2 * channels * stop, version)
            if total != size:
                raise ValueError("publisher recording size changed")
            path = args.out / f"{row['id']}.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            result = {"id": row["id"], "status": "success", "sample_rate_hz": rate, "source_samples": [start, stop],
                      "channels": channels, "source_etag": version, "source_header_sha256": header_digest,
                      "source_size": size,
                      "wav": path.name, "sha256": digest(path), "pcm_sha256": sha256(pcm).hexdigest()}
        except (OSError, ValueError) as exc:
            result = {"id": row["id"], "status": "failed", "error": str(exc)}
        attempted.append(result)
        print(f"{len(attempted)}/{len(registered)} {row['id']} {result['status']}", flush=True)
    write_json(args.out / "capture.json", {"plan_sha256": args.plan_sha256,
                                          "previous_capture_sha256": args.capture_sha256, "attempts": attempted})


def captured_rows(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    receipt = read_pinned(args.capture, args.capture_sha256)
    attempts = {row["id"]: row for row in receipt["attempts"]}
    if receipt["plan_sha256"] != args.plan_sha256 or attempts.keys() != {row["id"] for row in plan["rows"]}:
        raise ValueError("PCM receipt must account for the complete original plan")
    return [(row, attempts[row["id"]]) for row in plan["rows"]]


def stage_clocks(args):
    ctc, whisper = [], []
    args.out.mkdir(mode=0o700)
    for row, audio in captured_rows(args):
        if audio["status"] != "success":
            continue
        key = row["id"]
        source = args.capture.parent / audio["wav"]
        path = args.out / source.name
        if digest(source) != audio["sha256"]:
            raise ValueError(f"PCM source changed for {key}")
        path.hardlink_to(source)
        ctc.append({"parent": key, "speaker": row["speaker"], "review_stratum": row["label"],
                    "annotation": row["annotation"], "playback": {"file": path.name, "sha256": audio["sha256"]}})
        first, last = audio["source_samples"]
        whisper.append({"id": key, "file": path.name, "waveform_sha256": audio["sha256"],
                        "text": row["annotation"], "language": "en", "samples": last - first,
                        "sample_rate_hz": audio["sample_rate_hz"], "max_arrival_gap_ms": None})
    write_json(args.out / "ctc.json", {"review": ctc, "capture_sha256": args.capture_sha256})
    write_json(args.out / "whisper.json", {"cases": whisper, "capture_sha256": args.capture_sha256})


def end_of_words(items, expected):
    timed = [(word, item["end_s"]) for item in items for word in words(item["word"])]
    return timed[-1][1] if timed and [word for word, _ in timed] == expected else None


def score_clocks(args):
    registered = captured_rows(args)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"]}
    if ctc_rows.keys() != whisper_rows.keys() or ctc_rows.keys() != {
            row["id"] for row, audio in registered if audio["status"] == "success"}:
        raise ValueError("both word clocks must account for every successful capture")
    rows = []
    for row, audio in registered:
        key = row["id"]
        decision = {field: row[field] for field in ("id", "split", "label", "pair")}
        if audio["status"] != "success":
            rows.append(decision | {"status": "capture_failed", "detail": audio["error"]})
            continue
        a, b = ctc_rows[key], whisper_rows[key]
        if not a["hash"] == b["input_sha256"] == audio["sha256"]:
            raise ValueError(f"word clocks reference different PCM for {key}")
        offset = audio["source_samples"][0] / audio["sample_rate_hz"]
        expected = words(row["annotation"])
        end = row["speech"][-1]["interval_s"][1] - offset
        limits = [end_of_words(a["word_spans"], expected), end_of_words(b["words"], expected)]
        error = [abs(t - end) if t is not None else None for t in limits]
        event = row["event_interval_s"]
        before_event = event is None or all(t is not None and t <= event[0] - offset for t in limits)
        status = ("clock_qualified" if None not in error and max(error) <= .20 and before_event
                  else "unconfirmed")
        rows.append(decision | {"status": status, "publisher_word_end_s": end, "recognizer_word_end_s": limits,
                                "last_word_abs_error_s": error,
                                "event_interval_s": [t - offset for t in event] if event else None})

    selected = Counter((row["split"], row["label"]) for row in rows)
    split_rows = []
    for (fold, label), count in sorted(selected.items()):
        items = [row for row in rows if (row["split"], row["label"]) == (fold, label)]
        durations = [row["event_interval_s"][1] - row["event_interval_s"][0] for row in items
                     if row["status"] == "clock_qualified" and row["event_interval_s"]]
        split_rows.append({"split": fold, "label": label, "registered": count,
                           "results": dict(Counter(row["status"] for row in items)),
                           "qualified_median_event_s": median(durations) if durations else None})
    write_json(args.out, {"plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256,
                          "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
                          "scope": "Confirm last words independently. Event intervals are publisher annotations.",
                          "max_last_word_abs_error_s": .20, "summary": split_rows, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("register")
    registration.add_argument("--annotations", type=Path, required=True)
    registration.add_argument("--annotations-sha256", required=True)
    registration.add_argument("--exclude-text", type=Path)
    registration.add_argument("--per-event", type=int, default=12)
    retrieval = commands.add_parser("capture")
    staging = commands.add_parser("stage-clocks")
    scoring = commands.add_parser("score-clocks")
    for command in (retrieval, staging, scoring):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
    for command in (staging, scoring):
        command.add_argument("--capture", type=Path, required=True)
        command.add_argument("--capture-sha256", required=True)
    retrieval.add_argument("--capture", type=Path)
    retrieval.add_argument("--capture-sha256")
    for clock_name in ("ctc", "whisper"):
        scoring.add_argument(f"--{clock_name}", type=Path, required=True)
        scoring.add_argument(f"--{clock_name}-sha256", required=True)
    for command in (registration, retrieval, staging, scoring):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "register":
        if args.per_event < 1:
            parser.error("--per-event must be positive")
        register(args)
    elif args.command == "capture":
        capture(args)
    elif args.command == "stage-clocks":
        stage_clocks(args)
    else:
        score_clocks(args)


if __name__ == "__main__":
    main()
