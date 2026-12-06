"""Run a frozen MMAU Mini pilot through native Prism with and without acoustic input."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import check_output
from threading import Event

from training_suite.evals.mmau_mini import (
    DOMAINS, MMAU_TEST_MINI, SYSTEM_PROMPT, _prompt, _write_json, iter_samples, score_choice,
)


SEED = "prism-native-perception-pilot-1"
PER_DOMAIN = 6
BUDGET = 32


def identity(sample):
    return {"ordinal": sample.ordinal, "id": sample.id, "domain": sample.domain,
            "target": sample.answer, "audio_sha256": sha256(sample.audio).hexdigest(),
            "prompt_sha256": sha256(_prompt(sample).encode()).hexdigest()}


def prepare(parquet, out):
    samples = {domain: [] for domain in DOMAINS}
    for sample in iter_samples(parquet):
        samples[sample.domain].append(identity(sample))
    rows = []
    for group in samples.values():
        ranked = sorted(group, key=lambda row: sha256(f"{SEED}:{row['id']}".encode()).hexdigest())
        rows.extend(ranked[:PER_DOMAIN])
    if len(rows) != PER_DOMAIN * len(DOMAINS):
        raise ValueError("the pilot needs the declared number of independent rows per domain")
    _write_json(out, {"scope": "deterministic evaluation-only subset, chosen without model outputs",
                      "dataset": asdict(MMAU_TEST_MINI), "rows": sorted(rows, key=lambda row: row["ordinal"])})


def answer(backplane, sample, span):
    import torch

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _prompt(sample)}]
    with torch.inference_mode():
        packed = backplane.pack(messages, span)
    tokens, complete = backplane.generate_token_ids(packed, max_new_tokens=BUDGET, cancelled=Event())
    decoded, error = {}, None
    if complete:
        try:
            decoded = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
        except ValueError as exc:
            error = str(exc)
    reply = decoded.get("content") or ""
    prediction = score_choice(reply, sample.letters) if not decoded.get("tool_calls") else None
    return {"reply": reply, "prediction": prediction, "complete": complete,
            "error": error, "correct": prediction == sample.answer}


def measure(args):
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("native auditory pilot requires the broker-scoped GPU")
    frozen = args.manifest.read_bytes()
    if sha256(frozen).hexdigest() != args.manifest_sha256:
        raise ValueError("the frozen MMAU pilot manifest changed")
    manifest = json.loads(frozen)
    if manifest["dataset"] != asdict(MMAU_TEST_MINI):
        raise ValueError("the auditory comparison needs the pinned MMAU test shard")
    selected = {row["ordinal"]: row for row in manifest["rows"]}
    if len(selected) != PER_DOMAIN * len(DOMAINS):
        raise ValueError("the auditory comparison needs the complete balanced subset")
    teacher = json.loads((args.teacher / "summary.json").read_text())
    if not teacher["complete"] or teacher["system_prompt"] != SYSTEM_PROMPT:
        raise ValueError("the archived Omni teacher did not complete the matching prompt contract")
    args.out.mkdir(mode=0o700)
    profile = read_profile(args.profile)
    backplane, embed_pcm, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    receipt = {"dataset_sha256": MMAU_TEST_MINI.sha256, "manifest_sha256": args.manifest_sha256,
               "profile_sha256": sha256(args.profile.read_bytes()).hexdigest(), "runtime": metadata,
               "prism_max_tokens": BUDGET, "teacher_generation": teacher["generation"],
               "teacher_run_sha256": teacher["run_sha256"]}
    _write_json(args.out / "ready.json", receipt)
    observed = []
    for sample in iter_samples(args.parquet):
        if sample.ordinal not in selected:
            continue
        row = selected[sample.ordinal]
        reference = json.loads((args.teacher / f"row-{sample.ordinal:04}.json").read_text())
        if row != identity(sample) or reference["run_sha256"] != teacher["run_sha256"] or any(
            reference[key] != value for key, value in row.items()
        ):
            raise ValueError(f"the raw clip, question or teacher identity differs at {sample.ordinal}")
        pcm = check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
                            "-f", "s16le", "pipe:1"], input=sample.audio)
        if not pcm or len(pcm) % 2:
            raise ValueError("the archived sample produced invalid native PCM")
        span = embed_pcm(pcm, Event())
        if span is None:
            raise RuntimeError("native Omni audio encoder returned no feature span")
        item = {**row, "pcm_input_sha256": sha256(pcm).hexdigest(), "pcm_samples_hz16000": len(pcm) // 2,
                "audio": answer(backplane, sample, span), "without_audio": answer(backplane, sample, None),
                "teacher": {key: reference[key] for key in ("prediction", "correct")}}
        _write_json(args.out / f"row-{sample.ordinal:04}.json", item)
        observed.append(item)
        print(json.dumps({key: item[key] for key in ("ordinal", "domain", "audio", "without_audio", "teacher")}), flush=True)
        if len(observed) == len(selected):
            break
    if len(observed) != len(selected):
        raise ValueError("the native replay did not cover the pinned subset")
    counts = {
        domain: {lane: sum(row[lane]["correct"] for row in observed if row["domain"] == domain)
                 for lane in ("audio", "without_audio", "teacher")}
        for domain in DOMAINS
    }
    _write_json(args.out / "summary.json", {**receipt, "scope": "native projected Omni audio versus the same prompt without audio",
                                            "cases": len(observed), "cases_per_domain": PER_DOMAIN, "correct": counts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("prepare")
    run = commands.add_parser("run")
    for command in (freeze, run):
        command.add_argument("--parquet", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    for name in ("manifest", "profile", "teacher"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--manifest-sha256", required=True)
    run.add_argument("--gpu", required=True)
    run.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.parquet, args.out)
    else:
        measure(args)


if __name__ == "__main__":
    main()
