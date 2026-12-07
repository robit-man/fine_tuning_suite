"""Bind isolated cue and lexical controls to independently recognized waveforms."""

import argparse
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from replay_isolated_breath import DELAYED, ISOLATED, PLAIN, PREFIX, RAW_CUE, SHORT, STOCK
from score_talker_endpoint_factorial import lexical_metrics


LEXICAL = (STOCK, PLAIN, SHORT, DELAYED, ISOLATED)
CUE_ONLY = (RAW_CUE, PREFIX)


def stage(root, manifest, manifest_sha256):
    whisper, ctc, assignments = [], [], {}
    rows = manifest["rows"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("the comparison has repeated source cases")
    for row in rows:
        if set(row["arms"]) != set((*LEXICAL, *CUE_ONLY)):
            raise ValueError("unmatched native isolation arms")
        for arm, asset in row["arms"].items():
            name = str(Path("audio") / asset["file"])
            if digest(root / name) != asset["sha256"]:
                raise ValueError(f"native isolation asset changed: {name}")
            asset["file"] = name
            reference = "" if arm in CUE_ONLY else row["reference"]
            key = tuple((row["language"], reference, asset["sha256"]))
            if key not in assignments:
                identity = f"opening-{len(assignments):03d}"
                assignments[key] = identity
                whisper.append({"id": identity, "file": name, "language": row["language"], "text": reference,
                                "nonlexical": arm in CUE_ONLY, "waveform_sha256": asset["sha256"], "samples": asset["samples"],
                                "max_arrival_gap_ms": None})
                ctc.append({"parent": identity, "annotation": reference, "review_stratum": row["partition"],
                            "speaker": "baked-three-recording-voice",
                            "playback": {"file": name, "sha256": asset["sha256"]}})
            asset["score_id"] = assignments[key]
    write_json(root / "whisper-catalog.json", {"cases": whisper})
    write_json(root / "ctc-catalog.json", {"review": ctc})
    write_json(root / "catalog.json", {"manifest_sha256": manifest_sha256,
                                      "whisper_catalog_sha256": digest(root / "whisper-catalog.json"),
                                      "ctc_catalog_sha256": digest(root / "ctc-catalog.json"), "rows": rows})


def score(root, catalog, whisper, ctc):
    left = {row["id"]: row for row in whisper["rows"]}
    right = {row["parent"]: row for row in ctc["rows"]}
    identifiers = {asset["score_id"] for row in catalog["rows"] for asset in row["arms"].values()}
    if (catalog["whisper_catalog_sha256"] != whisper["catalog_sha256"]
            or catalog["ctc_catalog_sha256"] != ctc["input_sha256"]
            or left.keys() != right.keys() or left.keys() != identifiers
            or len(left) != len(whisper["rows"]) or len(right) != len(ctc["rows"])):
        raise ValueError("independent recognizers must cover the same registered waveforms")
    totals = {}
    for row in catalog["rows"]:
        ref = words(row["reference"])
        arms = row["arms"]
        for arm, asset in arms.items():
            w, c = left[asset["score_id"]], right[asset["score_id"]]
            if arm in CUE_ONLY:
                if (w["input_sha256"] != asset["sha256"] or c["hash"] != asset["sha256"]
                        or digest(root / asset["file"]) != asset["sha256"]
                        or w["reference"] or c["expected_prefix"] or w["word_error_rate"] is not None):
                    raise ValueError("cue-only recognition must compare the actual cue without a word reference")
                tokens = {"whisper": words(w["transcript"]), "ctc": words(c["decoded"])}
                asset.update({"candidates": tokens, "either_emitted_words": any(tokens.values()),
                              "both_emitted_words": all(tokens.values()),
                              "same_decoded_words": bool(tokens["ctc"]) and tokens["ctc"] == tokens["whisper"]})
            else:
                outcome = lexical_metrics(root, asset, ref, w, c)
                asset.update(outcome)
                asset["both_full"] = not any(outcome["edits"].values())
        for partition in ("all", row["partition"]):
            cohort = totals.setdefault(partition, {})
            for arm in LEXICAL:
                result = arms[arm]
                cohort.setdefault(arm, Counter()).update({
                    "registered": 1, "both_first": int(result["both_first"]), "both_full": int(result["both_full"]),
                    "whisper_edits": result["edits"]["whisper"], "ctc_edits": result["edits"]["ctc"],
                    "relative_to_delay_first_gains": int(result["both_first"] and not arms[DELAYED]["both_first"]),
                    "relative_to_delay_first_losses": int(arms[DELAYED]["both_first"] and not result["both_first"]),
                })
            for arm in CUE_ONLY:
                result = arms[arm]
                cohort.setdefault(arm, Counter()).update({
                    "registered": 1, "either_emitted_words": int(result["either_emitted_words"]),
                    "both_emitted_words": int(result["both_emitted_words"]),
                    "same_decoded_words": int(result["same_decoded_words"]),
                })
    write_json(root / "isolated-breath-results.json", {
        "scope": "Offline matched native PCM and independent transcription. Cue-only decoding is diagnostic. Naturalness and first-word onset still require listening.",
        "manifest_sha256": catalog["manifest_sha256"], "totals": totals, "rows": catalog["rows"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    parser.add_argument("--root", type=Path, required=True)
    for name in ("manifest", "catalog", "whisper", "ctc"):
        parser.add_argument(f"--{name}", nargs=2, metavar=("FILE", "SHA256"))
    args = parser.parse_args()

    def checked(name):
        bundle = getattr(args, name)
        if bundle is None:
            parser.error(f"--{name} is required for {args.phase}")
        return read_pinned(Path(bundle[0]), bundle[1])

    if args.phase == "stage":
        stage(args.root, checked("manifest"), args.manifest[1])
    else:
        score(args.root, checked("catalog"), checked("whisper"), checked("ctc"))
