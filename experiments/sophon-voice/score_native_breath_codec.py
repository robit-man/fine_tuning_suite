"""Score waveform-bound lexical differences on the original E2 conditioning factorial."""

import argparse
from collections import Counter
from pathlib import Path

from audit_guarded_openings import opening
from audit_opening_breath import digest, read_pinned, words, write_json
from score_talker_endpoint_factorial import lexical_metrics


PAIRS = (
    ("stock", "stock-code-only"),
    ("reset-after-short-breath", "reset-after-short-breath-code-only"),
    ("stock", "reset-after-short-breath"),
    ("stock-code-only", "reset-after-short-breath-code-only"),
)
LOCAL_WINDOWS = ("breath-window", "lexical-window")


def contrasts(document):
    windows = tuple(document.get("local_residual_windows", []))
    if windows and windows != LOCAL_WINDOWS:
        raise ValueError("unexpected native residual windows in the archived experiment")
    return (*PAIRS, *(("stock", window) for window in windows))


def stage(root, manifest, manifest_sha256):
    whisper, ctc, seen = [], [], {}
    pairs = contrasts(manifest)
    rows = manifest["rows"]
    if (Counter(row["role"] for row in rows) != manifest["cases_by_role"]
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("missing or repeated audio cases in the native render")
    for case in rows:
        if digest(root / "audio" / case["hard_codes_file"]) != case["hard_codes_sha256"]:
            raise ValueError(f"native hard-code trace changed for {case['id']}")
        expected = {arm for pair in pairs for arm in pair} if case["role"] == "breath" else set(pairs[0])
        if case["arms"].keys() != expected:
            raise ValueError(f"incomplete native codec contrast for {case['id']}")
        for arm in case["arms"].values():
            arm["file"] = str(Path("audio") / arm["file"])
            if digest(root / arm["file"]) != arm["sha256"]:
                raise ValueError(f"captured PCM differs for {case['id']}")
            signature = (case["reference"], arm["sha256"])
            if signature not in seen:
                identity = f"codec-{len(seen):03d}"
                seen[signature] = identity
                whisper.append({"id": identity, "file": arm["file"], "text": case["reference"],
                                "language": case["language"], "waveform_sha256": arm["sha256"],
                                "samples": arm["samples"], "max_arrival_gap_ms": None})
                ctc.append({"parent": identity, "annotation": case["reference"], "review_stratum": case["partition"],
                            "speaker": "baked-three-recording-voice",
                            "playback": {"file": arm["file"], "sha256": arm["sha256"]}})
            arm["score_id"] = seen[signature]
    write_json(root / "whisper-catalog.json", {"cases": whisper})
    write_json(root / "ctc-catalog.json", {"review": ctc})
    write_json(root / "codec-catalog.json", {"manifest_sha256": manifest_sha256,
                                              "whisper_sha256": digest(root / "whisper-catalog.json"),
                                              "ctc_sha256": digest(root / "ctc-catalog.json"),
                                              "local_residual_windows": manifest.get("local_residual_windows", []),
                                              "rows": rows})


def score(root, catalog, whisper, ctc):
    w = {row["id"]: row for row in whisper["rows"]}
    c = {row["parent"]: row for row in ctc["rows"]}
    needed = {arm["score_id"] for row in catalog["rows"] for arm in row["arms"].values()}
    if (catalog["whisper_sha256"] != whisper["catalog_sha256"] or catalog["ctc_sha256"] != ctc["input_sha256"]
            or not len(w) == len(whisper["rows"]) == len(c) == len(ctc["rows"]) or not w.keys() == c.keys() == needed):
        raise ValueError("both recognizers must cover the exact same pinned native audio")

    totals = {}
    pairs = contrasts(catalog)
    for row in catalog["rows"]:
        reference = words(row["reference"])
        arms = row["arms"]
        for arm in arms.values():
            key = arm["score_id"]
            arm.update(lexical_metrics(root, arm, reference, w[key], c[key]))
            arm["both_unrecoverable_first"] = all(opening(reference, text)["status"] == "first_word_unrecovered"
                                                   for text in arm["transcripts"].values())
            arm["both_full_text"] = not any(arm["edits"].values())
        for base, candidate in pairs:
            if base not in arms or candidate not in arms:
                continue
            left, right = arms[base], arms[candidate]
            for cohort in (row["role"], f"{row['role']}/{row['partition']}"):
                counts = totals.setdefault(cohort, {}).setdefault(f"{base}--{candidate}", Counter())
                counts.update({"n": 1, "base_both_first": int(left["both_first"]), "candidate_both_first": int(right["both_first"]),
                               "base_both_full": int(left["both_full_text"]), "candidate_both_full": int(right["both_full_text"]),
                               "first_gained": int(right["both_first"] and not left["both_first"]),
                               "first_lost": int(left["both_first"] and not right["both_first"])})
                counts.update({name + "_edits_delta": right["edits"][name] - left["edits"][name] for name in ("whisper", "ctc")})
    write_json(root / "codec-results.json", {
        "scope": "Fixed original Talker frames and E2 hard-code identity inside each residual contrast. Digital PCM and two recognizers.",
        "manifest_sha256": catalog["manifest_sha256"], "totals": totals, "rows": catalog["rows"],
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("stage", "score"))
    cli.add_argument("--root", type=Path, required=True)
    for name in ("manifest", "catalog", "whisper", "ctc"):
        cli.add_argument(f"--{name}", nargs=2, metavar=("FILE", "SHA256"))
    args = cli.parse_args()

    def read(name):
        pair = getattr(args, name)
        if pair is None:
            cli.error(f"--{name} is required for {args.phase}")
        return read_pinned(Path(pair[0]), pair[1])

    if args.phase == "stage":
        stage(args.root, read("manifest"), args.manifest[1])
    else:
        score(args.root, read("catalog"), read("whisper"), read("ctc"))
