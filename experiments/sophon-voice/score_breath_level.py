"""Score sample scope, acoustic effect and receipt timing on a paired opening-breath replay."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import soundfile

from audit_opening_breath import digest, write_json
from stream_breath_level import EDIT_END, EDIT_START, SAMPLE_RATE


def load_arm(root, arm):
    rows = [json.loads(line) for line in (root / f"{arm}.jsonl").read_text().splitlines()]
    events = [json.loads(line.removeprefix("BREATH_LEVEL "))
              for line in (root / f"{arm}-worker.log").read_text().splitlines() if line.startswith("BREATH_LEVEL ")]
    by_case = {}
    for row in rows:
        start = row["started_at"]
        span = row["end_seconds"]
        guarded = [event for event in events if start <= event["monotonic"] <= start + span]
        if row["case"] in by_case:
            raise ValueError(f"duplicate case {row['case']}")
        by_case[row["case"]] = row | {"breath_events": guarded}
    return by_case


def read_wav(path, row):
    signal, rate = soundfile.read(path, dtype="int16")
    if rate != SAMPLE_RATE or signal.ndim != 1 or signal.size != row["samples"]:
        raise ValueError(f"PCM shape or duration disagrees with the stream receipt: {path}")
    return signal


def energy_ratio_db(before, after):
    energy = [np.mean(signal[EDIT_START:EDIT_END].astype(np.float64) ** 2) for signal in (before, after)]
    if not all(energy):
        return None
    return float(10 * np.log10(energy[1] / energy[0]))


def same_render_control(root, case_id, after, event):
    name = event["original_packet"]
    if Path(name).name != name:
        raise ValueError("expected a recorded original packet name")
    packet = root / "raw-opening-packets" / name
    if digest(packet) != event["original_packet_sha256"]:
        raise ValueError(f"original packet changed for {case_id}")
    pcm = np.frombuffer(packet.read_bytes(), dtype="<i2")
    start, end = (event[key] for key in ("packet_start", "packet_end"))
    if not 0 <= start <= EDIT_START < EDIT_END <= end <= len(after) or end - start != len(pcm):
        raise ValueError(f"the complete original packet must match the streamed sample span for {case_id}")
    prefix = np.array_equal(after[start:EDIT_START], pcm[:EDIT_START - start])
    suffix = np.array_equal(after[EDIT_END:end], pcm[EDIT_END - start:])
    original = after.copy()
    original[start:end] = pcm
    path = root / f"{case_id}-same-render-stock.wav"
    soundfile.write(path, original, SAMPLE_RATE, subtype="PCM_16")
    return path, prefix and suffix, energy_ratio_db(original, after)


def run(root, panel):
    cases = json.loads(panel.read_text())["cases"]
    stock, causal = (load_arm(root, label) for label in ("stock", "causal"))
    if set(stock) != set(causal) or set(causal) != {case["id"] for case in cases}:
        raise ValueError("both arms must complete the sealed case panel")
    rows = []
    manifests = []
    for case in cases:
        case_id, role = case["id"], case["role"]
        reference, candidate = stock[case_id], causal[case_id]
        before_path, after_path = (root / f"{case_id}-{arm}.wav" for arm in ("stock", "causal"))
        before, after = read_wav(before_path, reference), read_wav(after_path, candidate)
        changes = [item for item in candidate["breath_events"] if item["applied"]]
        applied = len(changes)
        same_samples = before.size == after.size and [part["samples"] for part in reference["rx"]] == [
            part["samples"] for part in candidate["rx"]]
        protected = same_samples and np.array_equal(before[:EDIT_START], after[:EDIT_START]) and np.array_equal(
            before[EDIT_END:], after[EDIT_END:])
        guard_events = {"stock": reference["breath_events"], "causal": candidate["breath_events"]}
        hashes = {arm: {"file": path.name, "wav_sha256": digest(path)}
                  for arm, path in (("stock", before_path), ("causal", after_path))}
        same_render_scope, isolated_energy_db = None, None
        if applied == 1 and changes[0].get("original_packet"):
            same_render, same_render_scope, isolated_energy_db = same_render_control(root, case_id, after, changes[0])
            hashes["same-render-stock"] = {"file": same_render.name, "wav_sha256": digest(same_render)}
        rows.append({"id": case_id, "role": role, "applied": applied, "guard_events": guard_events,
                     "identical_packet_sizes": same_samples, "outside_window_bit_exact": protected,
                     "same_render_scope_bit_exact": same_render_scope, "isolated_energy_delta_db": isolated_energy_db,
                     "byte_identical": hashes["stock"]["wav_sha256"] == hashes["causal"]["wav_sha256"],
                     "energy_delta_db": energy_ratio_db(before, after) if len(before) >= EDIT_END and
                     len(after) >= EDIT_END else None,
                     "first_pcm_delta_ms": 1000 * (candidate["first_pcm"] - reference["first_pcm"]),
                     "samples_after_cancel": {"stock": reference["samples_after_cancel"],
                                              "causal": candidate["samples_after_cancel"]}})
        if role != "cancel":
            manifests.append({"id": case_id, "arms": hashes, "reference": case["reference"]})
    edited = [row for row in rows if row["applied"]]
    controls = [row for row in rows if row["role"] == "control"]
    cancelled = [row for row in rows if row["role"] == "cancel"]
    write_json(root / "comparison.json", {
        "scope": "Matched runs through original Talker websocket and Suite speech client, ending at digital PCM",
        "panel_sha256": digest(panel), "edit_window_samples": [EDIT_START, EDIT_END],
        "edited_openings": sum(row["role"] == "opening" for row in edited),
        "registered_openings": sum(row["role"] == "opening" for row in rows),
        "untouched_controls": sum(row["byte_identical"] and row["applied"] == 0 for row in controls),
        "registered_controls": len(controls),
        "median_edited_window_delta_db": median(row["energy_delta_db"] for row in edited) if edited else None,
        "median_edited_first_pcm_delta_ms": median(row["first_pcm_delta_ms"] for row in edited) if edited else None,
        "cancellation_gate": bool(cancelled) and all(not any(row["samples_after_cancel"].values()) for row in cancelled),
        "pcm_scope_gate": bool(edited) and all(row["outside_window_bit_exact"] for row in rows),
        "same_render_pcm_scope_gate": bool(edited) and all(row["same_render_scope_bit_exact"] for row in edited),
        "rows": rows,
    })
    asr_root = root / "lexical"
    audio = asr_root / "renders"
    audio.mkdir(parents=True)
    # The independent waveform scorer already consumes this frozen panel/manifest pair.
    asr_panel = asr_root / "native-panel.json"
    write_json(asr_panel, [{"id": row["id"], "reference": row["reference"]} for row in manifests])
    write_json(audio / "summary.json", {"panel_sha256": digest(asr_panel), "rows": manifests})
    ctc_rows = []
    for row in manifests:
        for label, arm in row["arms"].items():
            path = audio / arm["file"]
            path.symlink_to(root.resolve() / arm["file"])
            ctc_rows.append({"parent": row["id"], "annotation": row["reference"], "review_stratum": label,
                             "speaker": "baked-three-recording-voice",
                             "playback": {"file": str(path.relative_to(asr_root)), "sha256": arm["wav_sha256"]}})
    write_json(asr_root / "ctc-panel.json", {"review": ctc_rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.panel)
