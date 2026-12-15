"""Build a listening report from a sealed local baseline and matched provider captures."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from audit_opening_breath import read_pinned, write_json
from build_report import build
from voice_parity_requests import directed_line
from voice_parity_review import read_audio_index


def make_manifest(root, registration_path, registration_pin, selection_path, selection_pin, captures, voice_label):
    panel = read_pinned(registration_path, registration_pin)
    selection = read_pinned(selection_path, selection_pin)
    cases = selection["cases"]
    if (selection["registration_sha256"] != registration_pin or not cases
            or len(set(cases)) != len(cases) or set(cases) - panel["cases"].keys()):
        raise ValueError("The case selection must name unique cases from the registered panel")

    labels = {"phosphor": "Phosphor directed lab baseline", "synthesis": "Eleven v4", "real_time_speech": "Eleven v4 Turbo"}
    indexes, takes, sources = {}, {}, {}
    for key, (path, pin) in captures.items():
        provider = key != "phosphor"
        index, rows = read_audio_index(path, pin, panel, registration_pin, key if provider else "synthesis",
                                       reference=provider, allow_partial_reference=provider)
        if provider and index["voice_id"] != selection["voice_id"]:
            raise ValueError("Both provider routes must use the selected reference voice")
        indexes[key], takes[key] = index, rows
        sources[key] = {"label": labels[key] + " capture index", "path": str(path.relative_to(root)), "sha256": pin}
    sources["selection"] = {"label": "Sealed case selection", "path": str(selection_path.relative_to(root)),
                            "sha256": selection_pin}
    scheduled, registered = len(cases), len(panel["cases"])
    provider_takes = (takes["synthesis"], takes["real_time_speech"])
    matched_cases = {case for case in cases if all("path" in rows.get(case, {}) for rows in provider_takes)}
    matched = len(matched_cases)
    metrics = [{"group": "Matched coverage", "name": "Both provider recordings", "detail": f"{matched}/{scheduled} scheduled",
                "candidate": {"value": matched, "denominator": registered}}]
    for key, rows in takes.items():
        successful = [rows[case] for case in cases if "path" in rows.get(case, {})]
        failed = sum("error" in rows.get(case, {}) for case in cases)
        metrics.append({"group": labels[key], "name": "Scheduled render coverage",
                        "detail": f"{failed} failed captures and {scheduled - failed - len(successful)} unattempted requests",
                        "candidate": {"value": len(successful), "denominator": scheduled}})
        if key == "phosphor":
            continue
        for edge in ("first", "last"):
            field = f"request_to_{edge}_pcm_bytes_ms"
            values = [rows[case][field] for case in matched_cases if all(take[case][field] is not None for take in provider_takes)]
            if values:
                metrics.append({"group": labels[key], "name": f"Median request to {edge} PCM bytes", "unit": "ms",
                                "detail": f"Client request clock over {len(values)} matched cases",
                                "candidate": {"value": median(values)}})
    examples = []
    for case in cases:
        item = panel["cases"][case]
        tracks, missing = [], []
        for key, rows in takes.items():
            take = rows.get(case, {})
            if "path" in take:
                tracks.append({"label": labels[key], "path": str(take["path"].relative_to(root)), "sha256": take["sha256"]})
            else:
                missing.append(f"{labels[key]} ({take.get('error', 'unattempted')})")
        if tracks:
            text, detail = directed_line(item)
            if missing:
                detail += " Unavailable capture from " + ", ".join(missing) + "."
            examples.append({"id": case, "reference": text, "direction": detail,
                             "queue_text": takes["phosphor"][case]["controls"]["registered_request"]["prompt"],
                             "tracks": tracks})
    return {
        "schema": 1, "title": "Phosphor and ElevenLabs matched voice references",
        "date": max(row["captured_at"][:10] for rows in provider_takes for row in rows.values()),
        "scope": "Registered, text-directed speech at original PCM level. Includes the archived Phosphor lab baseline.",
        "summary": f"Both ElevenLabs routes captured {matched} of {scheduled} scheduled cases from the {registered}-case panel.",
        "arms": {"baseline": labels["phosphor"], "candidate": "Recorded provider references"},
        "setup": [{"label": "ElevenLabs voice", "value": voice_label},
                  {"label": "Provider routes", "value": "Eleven v4 Dialogue HTTP and Eleven v4 Turbo Dialogue WebSocket"},
                  {"label": "Local capture", "value": f"{indexes['phosphor']['model_id']} and the lab's archived Talker voice"}],
        "sources": sources, "metrics": metrics,
        "audio": {"selection": selection["selection_method"], "examples": examples},
        "method": ["Every track is original 24 kHz mono PCM16. Both provider routes use the same fixed voice, text and direction.",
                   "The provider clocks start before each request. Turbo includes opening a fresh socket and sending the full text.",
                   "The Phosphor capture is the archived directed lab baseline. The current emitted-affect fit has a separate report."],
        "qualifications": [{"name": "Naturalness and direction", "detail": "Independent blinded ratings and complete registered capture are pending."},
                           {"name": "Live speech", "detail": "Physical microphone-to-speaker timing and interruption have separate gates."}],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in ("registration", "selection", "phosphor", "synthesis", "real-time-speech"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--voice-label", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    captures = {key: (getattr(args, key).resolve(), getattr(args, f"{key}_sha256"))
                for key in ("phosphor", "synthesis", "real_time_speech")}
    root = args.root.resolve()
    report = make_manifest(root, args.registration, args.registration_sha256, args.selection.resolve(),
                           args.selection_sha256, captures, args.voice_label)
    write_json(args.manifest, report)
    build(args.manifest, args.out, root)


if __name__ == "__main__":
    main()
