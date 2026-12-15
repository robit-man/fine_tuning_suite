"""Score paired free Talker waveforms and verify zero-strength identity."""

from argparse import ArgumentParser
from pathlib import Path

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from evaluate_native_cue_contract import post_word_audio
from fit_cue_completion import final_cue
from training_suite.evals.transcription import word_error_counts
from training_suite.sophon_speech import MARKUP


ARMS = ("stock", "zero", "candidate")


def stage(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    manifests, identities = {}, {}
    for label in ARMS:
        directory = args.capture / label
        source_path, summary_path = directory / "source.json", directory / "summary.json"
        source_pin, summary_pin = digest(source_path), digest(summary_path)
        source, summary = read_pinned(source_path, source_pin), read_pinned(summary_path, summary_pin)
        if (source["panel_sha256"] != args.panel_sha256 or source["punctuation_fit_sha256"] != args.fit_sha256
                or source["arm"] != label or source["strength"] != (1. if label == "candidate" else 0.)
                or summary["completed"] != summary["replay_exact"] or summary["completed"] != len(panel)
                or [row["id"] for row in summary["rows"]] != [row[0] for row in panel]):
            raise ValueError(f"Missing or changed registered capture for {label}")
        manifests[label] = {row["id"]: row for row in summary["rows"]}
        identities[label] = {"source_sha256": source_pin, "summary_sha256": summary_pin, "voice": source["voice_sha256"],
                             "seed": source["seed"], "source": source["upstream_commit"]}
    for field in ("voice", "seed", "source"):
        if len({identity[field] for identity in identities.values()}) != 1:
            raise ValueError(f"Original comparison changed {field}")
    args.root.mkdir(mode=0o700)
    (args.root / "audio").mkdir()
    cases, clips = [], {}
    for name, language, tagged in panel:
        text = " ".join(MARKUP.sub("", tagged).split())
        arms = {}
        for label in ARMS:
            row = manifests[label][name]
            path = args.capture / label / f"{name}-replay.wav"
            checksum = digest(path)
            if (checksum != row["waveform_sha256"] or checksum != row["replay_sha256"]
                    or not row["native_replay_exact"] or row["tagged_text"] != tagged or row["language"] != language):
                raise ValueError(f"Original paired waveform changed for {name}/{label}")
            key = (checksum, text, language)
            if key not in clips:
                identifier = f"take-{len(clips) + 1:03}"
                relative = f"audio/{identifier}.wav"
                (args.root / relative).hardlink_to(path)
                clips[key] = {"id": identifier, "file": relative, "waveform_sha256": checksum, "text": text,
                              "language": language, "samples": row["replay_samples"], "max_arrival_gap_ms": None}
            arms[label] = {"audio": clips[key]["id"], "active_frames": row.get("punctuation_advance_frames", [])}
        cases.append({"id": name, "text": text, "terminal_cue": final_cue(tagged), "arms": arms})
    write_json(args.root / "whisper-input.json", {"cases": list(clips.values())})
    write_json(args.root / "ctc-input.json", {"review": [
        {"parent": clip["id"], "speaker": "stock", "review_stratum": "punctuation-advance", "annotation": clip["text"],
         "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}}
        for clip in clips.values()
    ]})
    write_json(args.root / "paired-input.json", {"panel_sha256": args.panel_sha256, "fit_sha256": args.fit_sha256,
                                                 "captures": identities, "cases": cases, "unique_audio": len(clips),
                                                 "whisper_input_sha256": digest(args.root / "whisper-input.json"),
                                                 "ctc_input_sha256": digest(args.root / "ctc-input.json")})


def score(args):
    plan = read_pinned(args.root / "paired-input.json", args.paired_input_sha256)
    catalog = read_pinned(args.root / "whisper-input.json", plan["whisper_input_sha256"])
    ctc = read_pinned(args.root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    if (ctc["input_sha256"] != plan["ctc_input_sha256"] or ctc["aligner_sha256"] != args.aligner_sha256
            or whisper["catalog_sha256"] != plan["whisper_input_sha256"] or whisper["asr_model_sha256"] != args.asr_sha256
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Both independent recognizers must score all unique original waveforms")
    clips = {row["id"]: row for row in catalog["cases"]}
    matrices = {clock: clock_transcripts(receipt, clips, clock)
                for clock, receipt in (("ctc", ctc), ("whisper", whisper))}
    a, b = {row["parent"]: row for row in ctc["rows"]}, {row["id"]: row for row in whisper["rows"]}
    measures = {}
    for identifier, clip in clips.items():
        path = args.root / clip["file"]
        if digest(path) != clip["waveform_sha256"]:
            raise ValueError("A scored waveform changed")
        text = clip["text"]
        intervals = supported_words(text, a[identifier], b[identifier])
        measures[identifier] = {"file": clip["file"], "sha256": clip["waveform_sha256"],
                                "duration_s": clip["samples"] / 24000,
                                "post_word": post_word_audio(path, text, intervals),
                                "clocks": {clock: {"transcript": values[identifier],
                                                   "counts": word_error_counts(text, values[identifier])}
                                           for clock, values in matrices.items()}}
    cases = plan["cases"]
    for row in cases:
        for arm in ARMS:
            take = row["arms"][arm]
            take.update(measures[take["audio"]])
    lexical = {arm: {clock: {"edits": sum(row["arms"][arm]["clocks"][clock]["counts"][0] for row in cases),
                             "words": sum(row["arms"][arm]["clocks"][clock]["counts"][1] for row in cases)}
                     for clock in matrices} for arm in ARMS}
    zero = sum(row["arms"]["stock"]["sha256"] == row["arms"]["zero"]["sha256"] for row in cases)
    terminal = [row for row in cases if row["terminal_cue"]]
    terminal_exact = sum(row["arms"]["stock"]["sha256"] == row["arms"]["candidate"]["sha256"] for row in terminal)
    changed = [row["id"] for row in cases if row["arms"]["stock"]["sha256"] != row["arms"]["candidate"]["sha256"]]
    regressions = {clock: [row["id"] for row in cases if row["id"] in changed
                           and row["arms"]["candidate"]["clocks"][clock]["counts"][0]
                           > row["arms"]["stock"]["clocks"][clock]["counts"][0]] for clock in matrices}
    tail_pairs = []
    for row in cases:
        stock, candidate = (row["arms"][arm]["post_word"] for arm in ("stock", "candidate"))
        if stock is not None and candidate is not None:
            tail_pairs.append({"id": row["id"], "active_stock_s": stock["active_s"],
                               "active_candidate_s": candidate["active_s"], "terminal_cue": row["terminal_cue"]})
    improved = sum(row["active_stock_s"] - row["active_candidate_s"] >= .2 for row in tail_pairs if not row["terminal_cue"])
    gates = {"zero_identity": zero == len(cases), "terminal_identity": terminal_exact == len(terminal),
             "ctc_retention": lexical["candidate"]["ctc"]["edits"] <= lexical["stock"]["ctc"]["edits"],
             "whisper_retention": lexical["candidate"]["whisper"]["edits"] <= lexical["stock"]["whisper"]["edits"],
             "changed_take_retention": not any(regressions.values()),
             "observed_tail_reduction": improved > 0}
    write_json(args.root / "qualification.json", {"scope": "Matched free generation on the original Talker, including zero strength and intentional terminal cues.",
                                                   "source_sha256": {"pairs": args.paired_input_sha256, "ctc": args.ctc_sha256,
                                                                     "whisper": args.whisper_sha256},
                                                   "cases": cases, "unique_audio": len(clips), "changed": changed, "lexical": lexical,
                                                   "changed_take_word_regressions": regressions,
                                                   "zero_identity": [zero, len(cases)], "terminal_identity": [terminal_exact, len(terminal)],
                                                   "post_word_pairs": tail_pairs, "reduced_nonterminal_tails": improved,
                                                   "diagnostic_gates": gates, "passes_diagnostic": all(gates.values())})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("stage")
    measure = commands.add_parser("score")
    for command in (build, measure):
        command.add_argument("--root", type=Path, required=True)
    for name in ("capture", "panel"):
        build.add_argument(f"--{name}", type=Path, required=True)
    for command, keys in ((build, ("panel", "fit")), (measure, ("paired-input", "ctc", "whisper", "aligner", "asr"))):
        for key in keys:
            command.add_argument(f"--{key}-sha256", required=True)
    args = parser.parse_args()
    stage(args) if args.action == "stage" else score(args)
