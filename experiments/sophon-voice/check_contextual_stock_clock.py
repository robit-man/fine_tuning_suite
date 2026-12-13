"""Check whether original native timing can bound localized pronunciation supervision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from audit_pronunciation_phones import anchors
from prepare_talker_codec_alignment import emitted_codes
from score_contextual_shared_eval import pinned

parser = ArgumentParser(description=__doc__)
parser.add_argument("comparison", type=Path)
parser.add_argument("shared", type=Path)
args = parser.parse_args()
shared = pinned(args.shared / "registration.json", args.shared / "registration.sha256")
source = shared["inputs"]["contextual"]
source_path = Path(source["path"])
context = read_pinned(source_path, source["sha256"])
catalog = args.comparison / "catalog"
clock_pins = catalog / "acoustic-capture.sha256"
waveforms = pinned(catalog / "registration.json", clock_pins)
native = read_pinned(source_path.parent / "latent" / "summary.json", context["native_summary_sha256"])
rows = {row["id"]: row for row in native["rows"]}
human = {row["id"]: row for row in context["cases"]}
ctc = {row["parent"]: row for row in pinned(catalog / "ctc" / "summary.json", clock_pins)["rows"]}
whisper = {row["parent"]: row for row in pinned(catalog / "whisper.json", clock_pins)["rows"]}
permitted = set(shared["partitions"]["train"])
findings, pairs = [], defaultdict(list)
for clip in waveforms["cases"]:
    key = clip["anchor_case"]
    if key not in permitted or clip["arm"] != "stock":
        continue
    captured, human_row = rows[key], human[key]
    count = emitted_codes(captured["latent_shape"][0])
    checksum = captured["waveform_sha256"]
    if (count * 960 != clip["samples"] or clip["samples"] != captured["replay_samples"]
            or len({checksum, clip["sha256"], ctc[clip["case"]]["hash"],
                    whisper[clip["case"]]["waveform_sha256"]}) != 1):
        raise ValueError(f"Stock timing does not bind to the original PCM for {key}")
    terms = words(clip["text_normalized"])
    offset = clip["word_offset"]
    if terms[offset] != human_row["focus"]:
        raise ValueError(f"Target transcript differs for {key}")
    intervals = {clock: anchors(spans, terms[:offset], terms[offset + 1:])
                 for clock, spans in (("ctc", ctc[clip["case"]]["word_spans"]),
                                      ("whisper", whisper[clip["case"]]["words"]))}
    positions = [index for index in range(count) if all(
        interval is not None and interval[0] <= (index + .5) * .04 < interval[1]
        for interval in intervals.values())]
    status = "aligned" if 0 < len(positions) < count else "missing_joint_word_interval"
    finding = {"id": key, "focus": human_row["focus"], "role": human_row["role"], "status": status,
               "stock_audio_sha256": checksum, "stock_frames": captured["latent_shape"][0],
               "stock_clock_intervals": intervals, "stock_codes": count, "stock_focus_codes": positions,
               "human_focus_codes": human_row["word_code_indices"]}
    findings.append(finding)
    pairs[human_row["reader"], human_row["focus"]].append(finding)
if {row["id"] for row in findings} != permitted or any(len(pair) != 2 for pair in pairs.values()):
    raise ValueError("The stock timing check needs every registered training pair")
write_json(args.shared / "stock-clock-preflight.json", {
    "scope": "Feasibility of focus-word supervision without changing the original native speech clock",
    "training_registration_sha256": digest(args.shared / "registration.json"),
    "original_native_capture_sha256": context["native_summary_sha256"],
    "recognition_evidence_sha256": digest(clock_pins),
    "counts": dict(Counter(row["status"] for row in findings)),
    "complete_pairs": sum(all(row["status"] == "aligned" for row in pair) for pair in pairs.values()),
    "total_pairs": len(pairs), "recordings": findings,
})
