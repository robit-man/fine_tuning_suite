"""Build a listening report from a sealed native cue diagnostic."""

from argparse import ArgumentParser
import json
from pathlib import Path

from build_report import build, pinned


ARMS = {"baseline": "baseline", "candidate": "native-cues"}


def manifest(args):
    result = json.loads(pinned(args.score, args.score_sha256))
    root = args.score.resolve().parent
    receipt = json.loads(pinned(root / "reply-audit.json", result["sources"]["reply-audit.json"]))
    index = json.loads(pinned(root / "audio-index.json", receipt["audio_index_sha256"]))
    catalog = json.loads(pinned(root / "whisper-input.json", result["sources"]["whisper-input.json"]))
    if result["scope"] != index["route"] or args.manifest.resolve().parent != root:
        raise ValueError("Use the matching capture and store the manifest beside the scored receipt")
    queued = result["scope"] == "local-lab-queued-text-to-original-talker"
    arms = {"baseline": "Ordinary request" if queued else "Plain input",
            "candidate": "Cue guidance" if queued else "Tagged input"}
    totals = result["totals"]
    rows = {row["id"]: row for row in result["rows"]}
    clips = {clip["id"]: clip for clip in catalog["cases"]}

    def metric(name, detail, pointer, denominator):
        return {"group": "Declared comparisons", "name": name, "detail": detail, **{
            label: {"value": {"source": "score", "pointer": f"/totals/{arm}/{pointer}"},
                    "denominator": {"source": "score", "pointer": f"/totals/{arm}/{denominator}"}}
            for label, arm in ARMS.items()
        }}

    metrics = [metric("Complete audio", "Original waveforms returned by the lab.", "captured", "attempted")]
    if queued:
        metrics.append(metric("Exact reply and cue placement", "Words and tag positions in model text.",
                              "reply_exact", "attempted"))
    for clock in ("ctc", "whisper"):
        label = "CTC" if clock == "ctc" else "Whisper"
        metrics.append(metric(f"{label} word edits", "Substitutions, deletions and insertions on common audio pairs.",
                              f"{clock}/edits", f"{clock}/words"))
    examples = []
    for case in result["paired_cases"]:
        tracks, reference = [], None
        for label, arm in ARMS.items():
            key = f"{case}--{arm}"
            row, clip = rows[key], clips[key]
            reference = clip["text"]
            tracks.append({"label": arms[label], "path": clip["file"], "sha256": clip["waveform_sha256"],
                           "transcript": row["audio"]["whisper"]["transcript"],
                           "transcript_source": "Automatic Whisper transcript"})
        examples.append({"id": case, "reference": reference, "tracks": tracks})
    baseline, tagged = (totals[arm] for arm in ARMS.values())
    return {
        "schema": 1, "title": args.title, "date": args.date, "arms": arms,
        "scope": ("Queued text through the resident model and original Talker." if queued
                  else "Direct synthesis through the lab and original Talker with the pinned default cloned voice."),
        "summary": (f"Captured {baseline['paired_audio']} complete pairs across {baseline['attempted']} registered lines. "
                    f"CTC counted {baseline['ctc']['edits']} and {tagged['ctc']['edits']} edits across "
                    f"{tagged['ctc']['words']} words per arm. Whisper counted {baseline['whisper']['edits']} and "
                    f"{tagged['whisper']['edits']}."),
        "setup": [{"label": "Voice", "value": "Pinned default clone"},
                  {"label": "Input path", "value": result["scope"]}],
        "sources": {"score": {"label": "Paired cue diagnostic", "path": args.score.name, "sha256": args.score_sha256}},
        "metrics": metrics,
        "audio": {"selection": "Every complete pair at the original PCM level.", "examples": examples},
        "method": ["Keep the spoken reference fixed and publish complete pairs in the same order for both arms.",
                   "Use both pinned CPU recognizers on the same captured WAVs."],
        "qualifications": [{"name": "Cue perception", "detail": "Independent listening judgments remain pending."},
                           {"name": "Live voice", "detail": "Physical mic-to-speaker qualification has its own receipt."}],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("score", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("score-sha256", "title", "date"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    spec = manifest(args)
    with args.manifest.open("x") as stream:
        json.dump(spec, stream, indent=2)
        stream.write("\n")
    build(args.manifest, args.out, args.manifest.parent)
