"""Cross-check matched native phrase waveforms with an independent word recognizer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from inspect_talker_lexical_edits import min_edits


ARMS = {"stock": "stock", "candidate": "100"}


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def pair_rows(path, pin):
    report = read_pinned(path, pin)
    plan = read_pinned(path.parent / "registration.json", report["registration_sha256"])
    cases = {(style, case): linked["text_sha256"] for style, group in plan["by_style"].items()
             for case, linked in group["links"].items()}
    pairs = {(row["style"], row["case"]): row for row in report["rows"]}
    if len(pairs) != len(report["rows"]) or pairs.keys() != cases.keys() or len(pairs) != report["overall"]["cases"]:
        raise ValueError("The matched score does not cover the registered waveform panel exactly")
    for role, arm in ARMS.items():
        summary = read_pinned(path.parent / f"{role}-score/summary.json", report[f"{role}_score_sha256"])
        lexical = {(row["style"], row["case"]): row for row in summary["rows"] if row["arm"] == arm}
        if lexical != {key: row["lexical"][arm] for key, row in pairs.items()}:
            raise ValueError(f"The report altered the archived {role} recognition evidence")
    for key, row in pairs.items():
        if row["script"] != cases[key]:
            raise ValueError("A waveform lost its registered script grouping")
        if not re.fullmatch(r"[a-z-]+", row["style"]) or not re.fullmatch(r"delivery-dev-\d+", row["case"]):
            raise ValueError("The registered waveform identifier is invalid")
    return pairs.values()


def prepare(args):
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    reviewed, sources, scores = {}, {}, {}
    pairs = []
    for label, source, pin in args.report:
        if label in sources or not re.fullmatch(r"[a-z0-9-]+", label):
            raise ValueError("Use distinct lowercase report labels")
        path = Path(source)
        sources[label] = pin
        for item in pair_rows(path, pin):
            row = {name: item[name] for name in ("style", "case", "script")}
            row["comparison"] = label
            row["views"] = {}
            for role, arm in ARMS.items():
                lexical = item["lexical"][arm]
                text, wave_sha = lexical["reference"], lexical["waveform_sha256"]
                key = (wave_sha, text)
                original = path.parent / role / row["style"] / arm / (row["case"] + ".wav")
                if digest(original) != wave_sha:
                    raise ValueError(f"The archived native WAV changed: {label}/{role}/{row['case']}")
                if key not in reviewed:
                    identifier = f"voice-{len(reviewed) + 1:05d}"
                    relative = f"audio/{identifier}.wav"
                    (args.out / relative).symlink_to(original.resolve(strict=True))
                    reviewed[key] = {"parent": identifier, "review_stratum": "original-native-phrase",
                                     "speaker": "default-clone", "annotation": text,
                                     "playback": {"file": relative, "sha256": wave_sha}}
                    scores[identifier] = {"transcript": lexical["transcript"], "word_edits": lexical["word_edits"]}
                identifier = reviewed[key]["parent"]
                if scores[identifier] != {"transcript": lexical["transcript"], "word_edits": lexical["word_edits"]}:
                    raise ValueError("Identical waveforms and reference text have conflicting archived recognition")
                row["views"][role] = identifier
            if item["lexical"]["stock"]["reference"] != item["lexical"]["100"]["reference"]:
                raise ValueError("The paired native renders must have identical text")
            pairs.append(row)
    write_json(args.out / "panel.json", {"sources": sources, "review": list(reviewed.values()), "whisper": scores,
                                        "pairs": pairs})


def edit_views(reference, observation, decoded):
    expected = tokens(reference)
    if not expected:
        raise ValueError("Lexical comparisons require nonempty reference words")
    whisper, ctc = tokens(observation["transcript"]), tokens(decoded)
    changes = {"whisper": min_edits(expected, whisper), "ctc": min_edits(expected, ctc)}
    if len(changes["whisper"]) != observation["word_edits"]:
        raise ValueError("Archived Whisper changes do not reproduce the original word error count")
    jointly = [edit for edit in changes["whisper"] if edit in changes["ctc"]]
    return {"word_count": len(expected), "first_word": {"whisper": whisper[:1] == expected[:1], "ctc": ctc[:1] == expected[:1]},
            "changes": changes, "agreed_edits": jointly, "transcripts": {"whisper": observation["transcript"], "ctc": decoded}}


def measure(pairs, scorer):
    sums = {role: Counter() for role in ARMS}
    groups = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for row in pairs:
        counts = {}
        for role, item in row["arms"].items():
            edits = item["changes"][scorer]
            counts[role] = len(edits)
            sums[role]["edits"] += len(edits)
            sums[role]["first_word"] += item["first_word"][scorer]
            sums[role]["exact"] += not edits
            sums[role].update(f"{change['region']}_{change['edit']}" for change in edits)
        groups[row["script"]] += [counts["candidate"] - counts["stock"], row["arms"]["stock"]["word_count"]]
    grouped = np.asarray(list(groups.values()))
    delta, words = grouped.sum(axis=0).tolist()
    rng = np.random.default_rng(20261212)
    sampled = grouped[rng.integers(0, len(grouped), (4000, len(grouped)))].sum(axis=1)
    return {"pairs": len(pairs), "reference_words": words, "script_clusters": len(grouped), "roles": sums,
            "word_error_delta_pp": 100 * delta / words,
            "word_error_delta_ci95_pp": np.quantile(100 * sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist()}


def compare(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    rows = {item["parent"]: item for item in ctc["rows"]}
    bindings = {item["parent"]: item for item in panel["review"]}
    if (ctc["input_sha256"] != args.panel_sha256 or rows.keys() != bindings.keys() or len(rows) != len(ctc["rows"])):
        raise ValueError("The independent recognizer must cover the frozen waveform panel exactly")
    views = {}
    for identifier, row in rows.items():
        reference = bindings[identifier]
        if row["hash"] != reference["playback"]["sha256"]:
            raise ValueError("The second scorer used a different waveform")
        views[identifier] = edit_views(reference["annotation"], panel["whisper"][identifier], row["decoded"])
    comparisons = defaultdict(list)
    for item in panel["pairs"]:
        comparisons[item["comparison"]].append({**item, "arms": {role: views[key] for role, key in item["views"].items()}})
    summary = {name: {"clocks": {clock: measure(pairs, clock) for clock in ("whisper", "ctc")},
                      "agreement": {role: sum(len(row["arms"][role]["agreed_edits"]) for row in pairs) for role in ARMS},
                      "rows": pairs} for name, pairs in comparisons.items()}
    write_json(args.out, {"scope": "Diagnostic paired lexical scores on original PCM, including stable minimum-edit paths.",
                          "panel_sha256": args.panel_sha256, "ctc_sha256": args.ctc_sha256, "comparisons": summary})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("--report", action="append", nargs=3, required=True, metavar=("LABEL", "PATH", "SHA256"))
    score = commands.add_parser("compare")
    for name in ("panel", "ctc"):
        score.add_argument(f"--{name}", required=True, type=Path)
        score.add_argument(f"--{name}-sha256", required=True)
    for command, handler in ((stage, prepare), (score, compare)):
        command.add_argument("--out", required=True, type=Path)
        command.set_defaults(run=handler)
    args = cli.parse_args()
    args.run(args)
