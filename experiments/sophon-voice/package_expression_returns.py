"""Pair original synthetic speech with its controls, heard events and word clocks."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words
from audit_pause_context import energy
from label_transition_context import checked_audio, index_by
from label_synthetic_acoustics import contour
from package_eleven_word_boundaries import annotate, balance, encode
from package_synthetic_speech import verified_archive
from training_suite.evals.transcription import word_error_counts


README = """# Expression returns

All takes are synthetic training data. Group by script_family across both speakers and all
controls, and exclude every family from independent testing. Check CONTENTS.sha256 before use.
No audio edits, silence trimming or gain changes. Every WAV is mono PCM16 at 24000 Hz.

Join takes, words and contours on id. Requested cue and strength describe the prompt. The
listening field is a model impression of distinct laughter (present, absent or uncertain)
and a short note. Recordings were shuffled, with cue names hidden during review. These are
neither human annotations nor verified intensity levels. Other expressions can contain laughs.
Each band contour is in dBFS at 20 ms steps with 40 ms Hann windows, first center at 10 ms.
Pitch and harmonicity use Praat autocorrelation at their own 10 ms clocks. Null indicates
missing support. Use the supplied times. Timbre and pitch may be unreliable on noise or
aperiodic laughter. Paired deltas in prosody.jsonl are directed minus plain, with pitch
in semitones. Word measurements use only the shared part of the two lexical clocks within
each take. Masked measurements are diagnostic. Use paired_weight for supervised comparisons.
The duration fields compare the same word on each take's own timing clock.
Band edges are 25, 150 and 4025 Hz. Each word records the intersected Whisper and CTC
anchors, attack statistics within -30 to +75 ms around the CTC start, and 5 ms RMS bins from
-40 to +80 ms. Peaks can be natural consonants. Null evidence has no weight. Word weights
balance script families, takes within a family, and usable words within a take.

pairs.jsonl associates a direction with its same-text, same-voice neutral control. Each
bracket is the CTC interval between two supported neighboring words, bounded by the clip
edges for initial or terminal cues. It may contain air, speech or silence. It is not an
isolated event duration. Never align recordings by the sample index of their partner.
Use return_weight for paired internal laugh-to-speech examples only. Both clips need exact
transcripts and both bordering words on both clocks. The directed clip needs a distinct
heard laugh, a pause of at least 160 ms and at least 240 ms after re-entry. The control
needs no heard laugh. An initial or terminal event is not a return. Keep these separate
for onset and release work. No automatic imitation of provider timbre or validation credit.

When the sources contain a Scribe event receipt, events.jsonl stores its original timed
proposals and overlap with supported words. A tag is an automatic proposal. A missing
tag gives no evidence that the cue was absent. Review events that cross an edit or word
boundary before using them as supervised targets. The hearing-based return weights remain
separate from Scribe proposals.
local-events.jsonl contains pinned YAMNet scores at 480 ms hops. Each window uses
975 ms of input and may contain several events or words. Use it for review rather
than as a frame-accurate boundary or as a listener's strength rating.
"""


def bracket(take, position):
    """Bound a cue with adjacent lexemes, without cutting out a supposed event."""
    tokens = take["words"]
    if not 0 <= position <= len(tokens):
        raise ValueError("Invalid neighboring words")
    left = tokens[position - 1]["alignment"] if position else None
    right = tokens[position]["alignment"] if position < len(tokens) else None
    if (position and not left) or (position < len(tokens) and not right):
        return None
    start = round(24000 * left["ctc"]["end_s"]) if left else 0
    end = round(24000 * right["ctc"]["start_s"]) if right else take["samples"]
    if not 0 <= start <= end <= take["samples"]:
        return None
    return [start, end]


def pair(plain, directed):
    if (
        plain["requested_cue"] is not None
        or not directed["requested_cue"]
        or plain["requested_style"] != "neutral"
        or plain["sha256"] == directed["sha256"]
        or any(
            plain[k] != directed[k]
            for k in ("script_family", "text", "speaker", "provider_voice_id")
        )
    ):
        raise ValueError("Expected distinct recordings of the same speaker and script")
    index = directed["cue_character_index"]
    if not 0 <= index <= len(directed["text"]):
        raise ValueError("Cue outside text")
    j = len(words(directed["text"][:index]))
    category = (
        "initial"
        if not j
        else "terminal"
        if j == len(directed["words"])
        else "internal"
    )
    blocked = []
    if category != "internal":
        blocked.append("placement")
    if directed["requested_style"] != "laugh":
        blocked.append("direction")
    if (
        directed["listening"]["heard"] != "present"
        or plain["listening"]["heard"] != "absent"
    ):
        blocked.append("listening")
    spans = {}
    for name, take in (("plain", plain), ("directed", directed)):
        if not take["lexical_exact_both"]:
            blocked.append(name + "_transcript")
        bounds = bracket(take, j)
        spans[name] = bounds
        if bounds is None:
            blocked.append(name + "_timing")
        elif name == "directed" and (
            bounds[1] - bounds[0] < 3840 or take["samples"] - bounds[1] < 5760
        ):
            blocked.append("short_context")
    return dict(
        family=directed["script_family"],
        plain=plain["id"],
        id=directed["id"],
        position=category,
        following=j,
        brackets=spans,
        excluded=blocked,
    )


def batch(root, group, pins):
    d = root / group

    def read(name):
        return read_pinned(d / (name + ".json"), pins[name])

    plan, corpus, labeled = read("request-plan"), read("corpus"), read("labeled-corpus")
    if (
        plan["provider"] != "ElevenLabs"
        or plan["sample_rate_hz"] != 24000
        or corpus["request_plan_sha256"] != pins["request-plan"]
        or labeled["corpus_sha256"] != pins["corpus"]
    ):
        raise ValueError("Broken source chain")
    ctc = index_by(
        read_pinned(d / "ctc/summary.json", labeled["ctc_sha256"])["rows"], "parent"
    )
    whisper = index_by(
        read_pinned(d / "whisper.json", labeled["whisper_sha256"])["rows"], "id"
    )
    notes = index_by(read("listening"), "id")
    if (
        not notes.keys()
        == ctc.keys()
        == whisper.keys()
        == index_by(plan["rows"], "id").keys()
    ):
        raise ValueError("Incomplete timing or listening evidence")
    proposals = {}
    if "events" in pins:
        source = read_pinned(d / "events/labels.json", pins["events"])
        proposals = index_by(source["rows"], "id")
        if (
            source["model"] != "scribe_v2"
            or source["corpus_sha256"] != pins["corpus"]
            or source["registered"] != len(notes)
            or not proposals.keys() <= notes.keys()
        ):
            raise ValueError("Event proposals do not match the registered audio")
    local = {}
    if "audio-events" in pins:
        measured = read("audio-events")
        local = index_by(measured["rows"], "id")
        if (
            measured["model"] != "yamnet-audioset"
            or measured["catalog_sha256"] != pins["corpus"]
            or measured["rate_hz"] != 16000
            or local.keys() != notes.keys()
        ):
            raise ValueError("Local event scores must account for all recordings")
        event_metadata = {k: v for k, v in measured.items() if k != "rows"}
    for request, capture, label in zip(
        plan["rows"], corpus["captures"], labeled["rows"], strict=True
    ):
        key = request["id"]
        a, b, note = ctc[key], whisper[key], notes[key]
        if (
            any(capture[k] != v for k, v in request.items())
            or any(label[k] != v for k, v in capture.items())
            or not capture["synthetic"]
            or capture["split"] != "train"
            or note["heard"] not in {"absent", "present", "uncertain"}
            or not a["hash"] == b["input_sha256"] == note["sha256"] == label["sha256"]
        ):
            raise ValueError("Mismatched waveform evidence")
        text = label["text"]
        edits = {
            k: word_error_counts(text, s)[0]
            for k, s in (("ctc", a["decoded"]), ("whisper", b["transcript"]))
        }
        if edits != label["word_edits"]:
            raise ValueError("Changed transcript evidence")
        pcm = checked_audio(d, label["file"], label["sha256"])
        spans = supported_words(text, a, b)
        take = {
            k: v
            for k, v in label.items()
            if k
            not in {
                "provider_request_id",
                "submitted_at",
                "first_pcm_ms",
                "final_pcm_ms",
                "label_status",
            }
        }
        take.update(
            file=group + "/" + label["file"],
            listening=note,
            words=[
                dict(index=i, word=w, alignment=spans.get(i))
                for i, w in enumerate(words(text))
            ],
        )
        proposal = proposals.get(key)
        if proposal and proposal["sha256"] != take["sha256"]:
            raise ValueError("Event proposals refer to different PCM")
        local_row = local.get(key)
        if local_row is not None:
            if local_row["sha256"] != take["sha256"]:
                raise ValueError("Local event scores refer to different PCM")
            local_row = dict(**local_row, source=event_metadata)
        yield take, pcm, proposal, local_row


def event_evidence(take, proposal):
    records = []
    for item in proposal["proposals"]:
        if item["type"] != "audio_event":
            continue
        start, end = item["start_sample"], item["end_sample"]
        if not 0 <= start < end <= take["samples"]:
            raise ValueError("Event clock extends outside original PCM")
        overlap = []
        for word in take["words"]:
            span = word["alignment"]
            if span is None:
                continue
            shared_start = max(start, round(span["start_s"] * 24000))
            shared_end = min(end, round(span["end_s"] * 24000))
            if shared_end > shared_start:
                overlap.append(
                    dict(
                        index=word["index"],
                        word=word["word"],
                        samples=shared_end - shared_start,
                    )
                )
        records.append(dict(**item, overlapping_supported_words=overlap))
    return dict(
        id=take["id"], sha256=take["sha256"], method="scribe_v2", events=records
    )


def word_voice(data, span):
    from audit_voiced_grain import window

    if span is None:
        return None
    start, end = span["start_s"], span["end_s"]
    margin = min(0.020, (end - start) / 5)
    start, end = start + margin, end - margin
    measures = window(data, start, end)
    freq = data["pitch"][(data["pitch_times"] >= start) & (data["pitch_times"] < end)]
    voiced = freq[freq > 0]
    if measures is None or len(voiced) < 3:
        return None
    return dict(**measures, median_f0_hz=float(np.median(voiced)))


def contrasts(pairs, labels):
    rows = []
    for p in pairs:
        key = p["id"]
        for plain, directed in zip(labels[p["plain"]], labels[key], strict=True):
            if (plain["index"], plain["word"]) != (directed["index"], directed["word"]):
                raise ValueError("Word pairing changed")
            a, b = plain["voice"], directed["voice"]
            pitch = noise = None
            if a and b:
                pitch = float(12 * np.log2(b["median_f0_hz"] / a["median_f0_hz"]))
                noise = b["hnr_median_db"] - a["hnr_median_db"]
            duration_delta = None
            if plain["alignment"] is not None and directed["alignment"] is not None:
                duration_delta = {}
                for clock, bounds in (
                    ("ctc", lambda r: (r["ctc"]["start_s"], r["ctc"]["end_s"])),
                    ("whisper", lambda r: r["whisper"]),
                ):
                    a_start, a_end = bounds(plain["alignment"])
                    b_start, b_end = bounds(directed["alignment"])
                    duration_delta[clock] = round(
                        1000 * ((b_end - b_start) - (a_end - a_start)), 2
                    )
            rows.append(
                dict(
                    id=key,
                    plain=p["plain"],
                    family=p["family"],
                    index=plain["index"],
                    word=plain["word"],
                    relative_word=plain["index"] - p["following"],
                    pitch_delta_st=pitch,
                    hnr_delta_db=noise,
                    word_duration_delta_ms=duration_delta,
                    excluded=bool(
                        plain["excluded"] or directed["excluded"] or pitch is None
                    ),
                )
            )
    eligible = Counter((r["family"], r["id"]) for r in rows if not r["excluded"])
    families = Counter(f for f, _ in eligible)
    for r in rows:
        f = r["family"]
        r["paired_weight"] = (
            0
            if r["excluded"]
            else 1 / (len(families) * families[f] * eligible[f, r["id"]])
        )
    return rows


def package(root, manifest, out):
    from audit_voiced_grain import inventory

    audio, takes, attacks, contours, proposals, local_events = {}, [], [], [], [], []
    labels = {}
    for group, pins in manifest.items():
        if group not in {
            "returns",
            "contrasts",
            "extension",
            "speech_laugh",
            "long_return",
            "emotion",
        }:
            raise ValueError("Unknown batch")
        for take, pcm, proposal, local_row in batch(root, group, pins):
            audio[take["file"]] = take["sha256"]
            takes.append(take)
            data = inventory(root / take["file"], take["sha256"])
            group_words = annotate(take, pcm)
            for word in group_words:
                word["voice"] = word_voice(data, word["alignment"])
            labels[take["id"]] = group_words
            attacks.extend(group_words)
            if proposal is not None:
                proposals.append(event_evidence(take, proposal))
            if local_row is not None:
                local_events.append(local_row)
            contours.append(
                dict(
                    id=take["id"],
                    **contour(pcm, data),
                    hnr_time_s=data["times"].round(6).tolist(),
                    hnr_db=[
                        round(float(v), 3) if v > -100 else None for v in data["hnr"]
                    ],
                    **{k: v.round(4).tolist() for k, v in energy(pcm).items()},
                )
            )
    if len(audio) != len(takes) or len(set(audio.values())) != len(takes):
        raise ValueError("Duplicate source")
    index_by(takes, "id")
    balance(attacks)
    controls = {}

    def actor(take):
        return (take["script_family"], take["speaker"])

    for t in takes:
        if not t["requested_cue"]:
            if actor(t) in controls:
                raise ValueError("Repeated control")
            controls[actor(t)] = t
    if any(
        sorted(t["requested_strength"] for t in takes if actor(t) == key) != [0, 0.5, 1]
        for key in controls
    ):
        raise ValueError("Incomplete contrast")
    pairs = [pair(controls[actor(t)], t) for t in takes if t["requested_cue"]]
    eligible = Counter(p["family"] for p in pairs if not p["excluded"])
    for p in pairs:
        p["return_weight"] = (
            0.0 if p["excluded"] else 1 / (len(eligible) * eligible[p["family"]])
        )
    prosody = contrasts(pairs, labels)
    returns = {p["id"] for p in pairs if p["return_weight"]}
    summary = dict(
        paired_words=len(prosody),
        paired_voice_targets=sum(bool(r["paired_weight"]) for r in prosody),
        takes=len(takes),
        families=len({t["script_family"] for t in takes}),
        speakers=Counter(t["speaker"] for t in takes),
        seconds=sum(t["samples"] for t in takes) / 24000,
        request_characters=sum(t["request_characters"] for t in takes),
        directions=Counter(t["requested_style"] for t in takes),
        exact=sum(t["lexical_exact_both"] for t in takes),
        words=len(attacks),
        timed=sum(r["alignment"] is not None for r in attacks),
        weighted=sum(r["training_weight"] > 0 for r in attacks),
        heard=Counter(t["listening"]["heard"] for t in takes),
        laugh_requests=Counter(
            t["listening"]["heard"] for t in takes if t["requested_style"] == "laugh"
        ),
        pairs=len(pairs),
        positions=Counter(p["position"] for p in pairs),
        return_pairs=sum(eligible.values()),
        return_families=len(eligible),
        return_speakers=Counter(t["speaker"] for t in takes if t["id"] in returns),
        exclusions=Counter(reason for p in pairs for reason in p["excluded"]),
    )
    payload = {
        name + ".jsonl": b"".join(map(encode, items))
        for name, items in (
            ("takes", takes),
            ("words", attacks),
            ("contours", contours),
            ("pairs", pairs),
            ("prosody", prosody),
        )
    }
    if any("events" in pins for pins in manifest.values()):
        payload["events.jsonl"] = b"".join(map(encode, proposals))
        summary["event_clock_takes"] = len(proposals)
        summary["event_proposals"] = Counter(
            item["text"] for clip in proposals for item in clip["events"]
        )
    if local_events:
        payload["local-events.jsonl"] = b"".join(map(encode, local_events))
        summary["local_event_takes"] = len(local_events)
    verified_archive(
        root,
        out,
        audio,
        {
            **payload,
            "README.md": README.encode(),
            "coverage.json": encode(summary),
            "inputs.json": encode(manifest),
        },
    )
    print(encode(summary).decode(), digest(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    package(
        args.manifest.parent, read_pinned(args.manifest, args.manifest_sha256), args.out
    )
