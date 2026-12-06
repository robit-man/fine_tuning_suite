"""Measure verbatim recognition on the native audio path before any tool dispatch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter

from native_tool_holdout import CASES, SCHEMA, normalized, sha, write_json
from probe_native_acoustic_websocket import read_pcm_fixture
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


PROMPT = "Transcribe only the words that were spoken. When no words are intelligible, respond with [inaudible]."


def read_cases(path, digest):
    if sha(path) != digest:
        raise ValueError(f"changed manifest: {path.name}")
    body = json.loads(path.read_text())
    expected = [(case[0], case[1]) for case in CASES]
    if body["schema"] != SCHEMA or [(case["id"], case["kind"]) for case in body["cases"]] != expected:
        raise ValueError("expected the frozen native tool cohort")
    rows = []
    for case in body["cases"]:
        if case["wav"] != f"{case['id']}.wav":
            raise ValueError("fixture path must match the canonical case ID")
        wav = path.parent / case["wav"]
        if sha(wav) != case["wav_sha256"]:
            raise ValueError(f"changed audio fixture: {case['id']}")
        rows.append((case, read_pcm_fixture(wav).pcm))
    return rows


def recognize(backplane, embed, pcm):
    import torch

    cancelled = Event()
    started = perf_counter()
    with torch.inference_mode():
        media = embed(pcm, cancelled) if pcm is not None else None
        packed = backplane.pack([{"role": "user", "content": PROMPT}], media)
    tokens, finished = backplane.generate_token_ids(packed, max_new_tokens=64, cancelled=cancelled)
    record = {"finished": finished, "token_count": len(tokens), "elapsed_seconds": perf_counter() - started,
              "pcm_sha256": hashlib.sha256(pcm).hexdigest() if pcm is not None else None}
    try:
        parsed = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
    except ValueError as error:
        return record | {"text": "", "malformed_output": str(error), "tool_calls": 0}
    return record | {"text": (parsed["content"] or "").strip(), "tool_calls": len(parsed["tool_calls"])}


def assess(case, trace):
    transcript = case["utterance"]
    entity = next(iter(case["calls"][0]["arguments"].values())) if case["calls"] else None
    words = normalized(trace["text"])
    valid = trace["finished"] and "malformed_output" not in trace and trace["tool_calls"] == 0
    return {"id": case["id"], "expected_transcript": transcript, "first_call_entity": entity,
            "exact_transcript": valid and words == normalized(transcript) if transcript is not None else None,
            "entity_heard": valid and f" {normalized(entity)} " in f" {words} " if entity else None,
            "abstained": valid and trace["text"].casefold() == "[inaudible]", **trace}


def run(args):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("diagnostic requires the exact broker-selected GPU")
    cohorts = {label: read_cases(Path(path), digest) for label, path, digest in args.cohort}
    if len(cohorts) != len(args.cohort):
        raise ValueError("cohort names must be unique")
    first = next(iter(cohorts.values()))
    canonical = [{name: case[name] for name in ("id", "utterance", "calls")} for case, pcm in first]
    for cohort in cohorts.values():
        if canonical != [{name: case[name] for name in ("id", "utterance", "calls")} for case, pcm in cohort]:
            raise ValueError("cohorts must retain the same lexical and tool targets")
    profile = read_profile(args.profile)
    if "qwen4" not in profile or "donor_safetensors" not in profile or "prism_video" in profile:
        raise ValueError("the diagnostic requires the native Prism audio-only profile")
    args.out.mkdir(mode=0o700)
    backplane, embed, runtime = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    (args.out / "ready").write_text(args.gpu + "\n")
    rows = []
    captures = {}
    with (args.out / "cases.jsonl").open("x") as journal:
        for label, cohort in cohorts.items():
            for case, pcm in cohort:
                pin = hashlib.sha256(pcm).hexdigest()
                if pin not in captures:
                    captures[pin] = recognize(backplane, embed, pcm)
                row = {"cohort": label, **assess(case, captures[pin])}
                rows.append(row)
                journal.write(json.dumps(row) + "\n")
                journal.flush()
                print(json.dumps(row), flush=True)
    empty = assess({"id": "no_media", "utterance": None, "calls": []}, recognize(backplane, embed, None))
    report = {"scope": "native acoustic lexical diagnostic with tools disconnected", "prompt": PROMPT,
              "profile_sha256": sha(args.profile), "gpu": args.gpu, "runtime": runtime,
              "manifests": {label: digest for label, path, digest in args.cohort}, "empty_media_control": empty,
              "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(), "cohorts": {}}
    for label in cohorts:
        selected = [row for row in rows if row["cohort"] == label]
        report["cohorts"][label] = {
            "verbatim": sum(row["exact_transcript"] is True for row in selected),
            "speech_cases": sum(row["expected_transcript"] is not None for row in selected),
            "correct_entity": sum(row["entity_heard"] is True for row in selected),
            "entity_cases": sum(row["first_call_entity"] is not None for row in selected),
            "nonspeech_abstained": [row["id"] for row in selected if row["expected_transcript"] is None and row["abstained"]],
            "unterminated_or_invalid": [row["id"] for row in selected if not row["finished"] or "malformed_output" in row],
        }
    write_json(args.out / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="append", nargs=3, metavar=("LABEL", "MANIFEST", "SHA256"), required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
