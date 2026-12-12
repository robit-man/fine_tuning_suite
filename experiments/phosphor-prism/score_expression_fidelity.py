"""Measure lexical retention in matched renders with an independent ASR model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

from training_suite.evals.transcription import word_error_rate
from transcribe_expression_replay import load_decoder, transcribe


def score_sample(model, directory, file, digest, reference, cache):
    if Path(file).name != file:
        raise ValueError("audio fixture filename must be local to its manifest")
    data = (directory / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"render digest mismatch: {file}")
    if digest not in cache:
        cache[digest] = transcribe(model, data, language="en")["text"]
    transcript = cache[digest]
    return {"text": transcript, "expected": reference, "wer": word_error_rate(reference, transcript)}


def curriculum_screen(model, directory, groups, cache, *, report=None):
    scores = defaultdict(lambda: {"groups": 0, "exact_spoken_requests": 0, "lexically_eligible_targets": 0})
    evidence = []
    for group in groups:
        request = score_sample(model, directory, group["request_file"], group["request_sha256"],
                               group["spoken_request"], cache)
        score = scores[group["split"]]
        score["groups"] += 1
        score["exact_spoken_requests"] += request["wer"] == 0
        targets = {}
        for level, asset in group["variants"].items():
            target = score_sample(model, directory, asset["file"], asset["waveform_sha256"], group["verbatim"], cache)
            eligible = request["wer"] == 0 and target["wer"] == 0
            targets[level] = {**target, "audio_sha256": asset["waveform_sha256"], "lexically_eligible": eligible}
            score["lexically_eligible_targets"] += eligible
        evidence.append({"id": group["id"], "split": group["split"], "style": group["style"],
                         "input_sha256": group["request_sha256"], "request": request, "targets": targets})
        if report is not None:
            report(len(evidence), len(groups), group["id"])
    return {"scope": "independent lexical screen, expression realization requires separate review",
            "counts": dict(scores), "groups": evidence}


def intensity_screen(model, directory, cases, cache):
    results = []
    by_delivery = defaultdict(lambda: {"cases": 0, "exact": 0})
    for case in cases:
        result = score_sample(model, directory, case["file"], case["waveform_sha256"], case["line"], cache)
        delivery = case["intended_delivery"]
        by_delivery[delivery]["cases"] += 1
        by_delivery[delivery]["exact"] += result["wer"] == 0
        results.append({"id": case["id"], "delivery": delivery, "level": case["level"],
                        "wav_sha256": case["waveform_sha256"], **result})
    return {"scope": "independent lexical screen of authored intensity controls",
            "exact": sum(row["wer"] == 0 for row in results), "by_delivery": dict(by_delivery), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--curriculum-only", action="store_true", help="Screen caller and target recordings by split")
    args = parser.parse_args()
    record = json.loads((args.renders / "summary.json").read_text())
    if args.curriculum_only and not record.get("groups"):
        parser.error("--curriculum-only requires a render manifest with groups")
    model, gpu = load_decoder(args.model, device=args.device)
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    cache = {}
    if args.curriculum_only:
        def progress(done, total, group):
            print(f"screened {done}/{total} {group}", flush=True)

        result = {"scope": "ASR lexical screen over frozen caller and target renders",
                  "model": str(args.model.resolve()), "gpu_uuid": gpu, "device": args.device,
                  "curriculum": curriculum_screen(model, args.renders, record["groups"], cache, report=progress)}
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    if record.get("scope") == "authored fixed-word Talker controls":
        result = intensity_screen(model, args.renders, record["cases"], cache)
        result.update(model=str(args.model.resolve()), gpu_uuid=gpu)
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    rows = {"plain": [], "expressive": []}
    for pair in record["pairs"]:
        reference = pair["plain"]["text"]
        for branch, results in rows.items():
            sample = pair[branch]
            evidence = score_sample(model, args.renders, sample["file"], sample["waveform_sha256"], reference, cache)
            results.append({"case": pair["id"], **evidence})
    statistics = {
        name: {"exact": sum(row["wer"] == 0 for row in results),
               "cases": len(results), "mean_case_wer": mean(row["wer"] for row in results)}
        for name, results in rows.items()
    }
    result = {"scope": "ASR lexical proxy over frozen generated audio", "model": str(args.model.resolve()),
              "gpu_uuid": gpu, "statistics": statistics, "cases": rows}
    if "groups" in record:
        result["curriculum"] = curriculum_screen(model, args.renders, record["groups"], cache)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
