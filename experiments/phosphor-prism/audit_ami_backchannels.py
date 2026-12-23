"""Compare the Egg's speech-onset thresholds on manually labeled AMI backchannels."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


NITE = "{http://nite.sourceforge.net/}"
RATE = 16_000
FRAME = 320
LEAD = 640 * RATE // 1_000
TAIL = 1_440 * RATE // 1_000
TOLERANCE = 80 * RATE // 1_000
START_THRESHOLDS_MS = (128, 256, 384, 512)
LABELS = {"ami_da_1": "Backchannel", "ami_da_9": "Assess"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def xml(archive, member):
    return ET.fromstring(archive.read(member))


def words_and_acts(archive, meeting, actor, labels=LABELS):
    prefix = f"{meeting}.{actor}"
    word_file = f"{prefix}.words.xml"
    entries = list(xml(archive, f"words/{word_file}"))
    indices = {word.attrib[NITE + "id"]: i for i, word in enumerate(entries) if NITE + "id" in word.attrib}
    lexical = {}
    for i, word in enumerate(entries):
        if (word.tag == "w" and word.get("punc") != "true" and word.get("starttime") and word.get("endtime")
                and word.text and word.text.strip()):
            start = round(float(word.get("starttime")) * RATE)
            end = round(float(word.get("endtime")) * RATE)
            if start < end:
                lexical[i] = (start, end, word.text.strip())
    acts = []
    for element in xml(archive, f"dialogueActs/{prefix}.dialog-act.xml").findall("dact"):
        pointer = next((node for node in element.findall(NITE + "pointer") if node.get("role") == "da-aspect"), None)
        if pointer is None:
            continue
        label = pointer.attrib["href"].partition("#id(")[2].removesuffix(")")
        if labels is not None and label not in labels:
            continue
        selected = []
        for child in element.findall(NITE + "child"):
            filename, marker, span = child.attrib["href"].partition("#")
            if not marker or filename != word_file:
                raise ValueError(f"dialogue act refers outside the pinned word track: {prefix}")
            refs = span.split("..")
            if not 1 <= len(refs) <= 2 or not all(ref.startswith("id(") and ref.endswith(")") for ref in refs):
                raise ValueError(f"unsupported NITE range: {prefix}")
            left, right = (indices[refs[index][3:-1]] for index in (0, len(refs) - 1))
            if right < left:
                raise ValueError(f"reversed NITE range: {prefix}")
            selected.extend(lexical[i] for i in range(left, right + 1) if i in lexical)
        if selected:
            acts.append((element.attrib[NITE + "id"], label, sorted(selected)))
    return sorted(lexical.values()), acts


def shortlist(archive, meetings):
    ontology = {node.attrib[NITE + "id"]: node.get("gloss") for node in xml(archive, "ontologies/da-types.xml").iter()}
    if any(ontology.get(key) != label for key, label in LABELS.items()):
        raise ValueError("manual dialogue act meanings differ from the pinned AMI ontology")
    metadata = {row.attrib["observation"]: row for row in xml(archive, "corpusResources/meetings.xml").findall("meeting")}
    seen_speakers = set()
    found, exclusions = [], Counter()
    for meeting in meetings:
        participants = {person.attrib["nxt_agent"]: (int(person.attrib["channel"]), person.attrib["global_name"])
                        for person in metadata[meeting].findall("speaker")}
        identities = {identity for _, identity in participants.values()}
        if seen_speakers & identities or {ch for ch, _ in participants.values()} != set(range(4)):
            raise ValueError("the selected AMI meetings share speakers or have an unexpected channel assignment")
        seen_speakers.update(identities)
        tracks = {actor: words_and_acts(archive, meeting, actor) for actor in participants}
        starts = {actor: [start for start, _, _ in pair[0]] for actor, pair in tracks.items()}
        for actor, (words, acts) in tracks.items():
            for act_id, label, selected in acts:
                start, end = min(item[0] for item in selected), max(item[1] for item in selected)
                if start < LEAD or end - start > RATE * 1.2:
                    exclusions["outside_short_onset_panel"] += 1
                    continue
                previous = bisect_left(starts[actor], start)
                if previous and max(word[1] for word in words[max(0, previous - 8):previous]) > start - RATE * .32:
                    exclusions["recent_actor_speech"] += 1
                    continue
                partner = []
                for other in participants.keys() - {actor}:
                    stop = bisect_left(starts[other], start + TOLERANCE)
                    if any(left <= start and right >= start + RATE * .12 for left, right, _ in tracks[other][0][max(0, stop - 8):stop]):
                        partner.append(other)
                if len(partner) != 1:
                    exclusions["no_single_overlapping_floor_speaker"] += 1
                    continue
                found.append({"annotation": act_id, "meeting": meeting, "label": LABELS[label],
                              "actor_channel": participants[actor][0], "other_channel": participants[partner[0]][0],
                              "start": start, "end": end, "words": " ".join(word.casefold() for _, _, word in selected)})
    return sorted(found, key=lambda row: (row["meeting"], row["start"], row["actor_channel"])), exclusions


def score_window(pcm, model, onset, offset):
    vad = SileroSpeechProbability(model)
    frames = [pcm[i:i + 2 * FRAME] for i in range(0, len(pcm), 2 * FRAME)]
    probabilities = [vad(frame) for frame in frames]
    stats = {}
    for start_ms in START_THRESHOLDS_MS:
        sequence = iter(probabilities)
        detector = SophonVoiceBoundaries(lambda _: next(sequence), start_ms=start_ms)
        starts = [(boundary.detected_at_seq + 1) * FRAME for i, frame in enumerate(frames)
                  for boundary in detector.feed(i, frame) if boundary.kind == "speech_started"]
        detected = next((position for position in starts if onset - TOLERANCE <= position <= offset + TOLERANCE), None)
        stats[str(start_ms)] = {"earlier_activity_detected": any(position < onset - TOLERANCE for position in starts),
                                "annotation_overlap_trigger_ms": (1000 * (detected - onset) / RATE
                                                                  if detected is not None else None)}
    return stats


def summarize(rows):
    counts = Counter(row["label"] for row in rows)
    outcomes = {str(threshold): {label: {
        "events": total,
        "triggers_during_annotated_utterance": sum(row["boundary"][str(threshold)]["annotation_overlap_trigger_ms"] is not None
                                                   for row in rows if row["label"] == label),
        "activity_trigger_before_annotation": sum(row["boundary"][str(threshold)]["earlier_activity_detected"]
                                                   for row in rows if row["label"] == label),
    } for label, total in counts.items()} for threshold in START_THRESHOLDS_MS}
    return {"labels": counts, "speech_start_thresholds_ms": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "inventory", "vad", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    if inventory["license"] != "CC-BY-4.0":
        raise ValueError("use the official CC BY 4.0 AMI headset release")
    assets = {}
    for row in inventory["tracks"]:
        path = args.inventory.parent / row["path"]
        key = row["meeting"], row["channel"]
        if key in assets or digest(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError(f"changed or duplicate AMI headset track: {key}")
        assets[key] = path, row["frames"]
    with ZipFile(args.archive) as archive:
        rows, exclusions = shortlist(archive, sorted({meeting for meeting, _ in assets}))
    accepted = []
    for row in rows:
        path, total_frames = assets[row["meeting"], row["actor_channel"]]
        origin = row["start"] - LEAD
        if origin + LEAD + TAIL > total_frames:
            exclusions["headset_ends_before_window"] += 1
            continue
        with wave.open(str(path), "rb") as audio:
            if audio.getparams()[:3] != (1, 2, RATE) or audio.getnframes() != total_frames:
                raise ValueError(f"AMI headset clock changed: {path.name}")
            audio.setpos(origin)
            pcm = audio.readframes(LEAD + TAIL)
        if len(pcm) != 2 * (LEAD + TAIL):
            raise ValueError("truncated frozen headset window")
        boundary = score_window(pcm, args.vad, LEAD, row["end"] - origin)
        accepted.append({**row, "window_start": origin, "window_sha256": sha256(pcm).hexdigest(), "boundary": boundary})
    word_labels = defaultdict(set)
    for row in accepted:
        word_labels[row["words"]].add(row["label"])
    reused_words = {word for word, labels in word_labels.items() if len(labels) == len(LABELS)}
    result = {
        "scope": "Offline replay of the incoming speaker's close microphone. Human dialogue-act labels supply the "
                 "target event. Timed partner words identify one overlapping speaker. Assess is a semantic contrast; "
                 "it does not prove deliberate interruption or floor seizure.",
        "manual_archive_sha256": digest(args.archive), "headset_inventory_sha256": digest(args.inventory),
        "vad_model_sha256": digest(args.vad), "sample_rate": RATE,
        "onset_grace_ms": int(TOLERANCE * 1000 / RATE), "exclusions": exclusions,
        "all_selected": summarize(accepted), "same_lexical_form": summarize([row for row in accepted
                                                                               if row["words"] in reused_words]),
        "meetings": sorted({row["meeting"] for row in accepted}), "rows": accepted,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
