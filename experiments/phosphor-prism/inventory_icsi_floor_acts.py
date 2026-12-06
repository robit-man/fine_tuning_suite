"""Locate explicit ICSI MRDA backchannels and floor grabs on their source channel clocks."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile


NITE_ID = "{http://nite.sourceforge.net/}id"
PRE_ONSET_S = 0.08


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def category(label):
    main, _, disruption = label.partition(".")
    tags = main.split("^")
    if "fg" in tags and tags[0] != "b":
        return "floor_grab"
    if tags[0] == "b" and "fg" not in tags:
        return "backchannel"
    if tags == ["%-"] or disruption == "%-":
        return "interrupted"
    return None


def intake(path):
    meetings = defaultdict(list)
    skipped = Counter()
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.startswith("ICSI/DialogueActs/") or not member.endswith(".dialogue-acts.xml"):
                continue
            meeting = Path(member).name.split(".")[0]
            for node in ET.fromstring(archive.read(member)).findall("dialogueact"):
                try:
                    start, end = float(node.attrib["starttime"]), float(node.attrib["endtime"])
                    participant, channel = node.attrib["participant"], node.attrib["channel"]
                except (KeyError, ValueError):
                    skipped["missing_clock_or_channel"] += 1
                    continue
                if not (isfinite(start) and isfinite(end) and 0 <= start < end and participant and channel):
                    skipped["invalid_clock_or_channel"] += 1
                    continue
                label = node.get("original-type", node.get("type", ""))
                meetings[meeting].append((start, end, participant, channel, label, node.attrib[NITE_ID]))
    return meetings, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meetings, excluded = intake(args.archive)
    inventory = {}
    rows = []
    for meeting, nodes in sorted(meetings.items()):
        sources = Counter()
        overlap = Counter()
        ongoing = []
        for start, end, speaker, channel, label, act_id in sorted(nodes):
            ongoing = [node for node in ongoing if node[1] > start - PRE_ONSET_S]
            kind = category(label)
            if kind:
                sources[kind] += 1
                if kind in ("backchannel", "floor_grab"):
                    previous = {(node[2], node[3]) for node in ongoing
                                if node[2] != speaker and node[0] <= start - PRE_ONSET_S and node[3] != channel
                                and node[4] not in ("x", "%")}
                    if previous:
                        overlap[kind] += 1
                        rows.append({
                            "meeting": meeting, "act_id": act_id, "label": kind, "source_label": label,
                            "actor": speaker, "channel": channel, "start_s": start, "end_s": end,
                            "other_channels": sorted({other_ch for _, other_ch in previous}),
                        })
            ongoing.append((start, end, speaker, channel, label, act_id))
        inventory[meeting] = {"source_label_counts": sources, "with_ongoing_partner": overlap,
                              "speaker_ids": sorted({node[2] for node in nodes})}
    total = Counter(row["label"] for row in rows)
    with args.output.open("x") as stream:
        json.dump({"scope": "Annotation and timing inventory. MRDA marks intent. Audio and live policy are awaiting replay.",
                   "archive_sha256": digest(args.archive), "partner_active_at_prior_s": PRE_ONSET_S,
                   "counts": total, "excluded_annotation_rows": excluded, "meetings": inventory, "rows": rows},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"meetings": len(meetings), "with_ongoing_partner": total, "excluded_annotation_rows": excluded}))


if __name__ == "__main__":
    main()
