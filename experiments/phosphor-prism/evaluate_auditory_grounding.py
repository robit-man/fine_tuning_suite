"""Compare remembered labels with same-prompt audio substitutions and question-only controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Event

from training_suite.evals.inkling_preservation import _write_json

LETTERS = "ABCD"
SCHEMA = "robit.sophon-auditory-grounding.v1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def order(salt: str, value: str) -> str:
    return digest((salt + "\0" + value).encode())


def question_for(corpus: str, choices: list[str]) -> str:
    question = "Which sound do you hear?" if corpus == "esc50" else "Which digit is spoken?"
    return question + " Reply with only the matching option letter.\n" + "\n".join(
        f"{letter}. {value.replace('_', ' ')}" for letter, value in zip(LETTERS, choices, strict=True)
    )


def freeze(inventory: Path, expected_sha256: str, out: Path, *, per_label=8, exclude=()) -> dict:
    payload = inventory.read_bytes()
    if digest(payload) != expected_sha256:
        raise ValueError("auditory source inventory does not match its frozen hash")
    if per_label < 1:
        raise ValueError("auditory cohort requires at least one pair per label")
    excluded_hashes = set()
    exclusion_receipts = []
    for source in exclude:
        encoded = source.read_bytes()
        previous = json.loads(encoded)
        if previous["schema"] != SCHEMA or previous["inventory_sha256"] != expected_sha256:
            raise ValueError("auditory exclusions must come from the same frozen source inventory")
        exclusion_receipts.append(digest(encoded))
        excluded_hashes.update(case[role]["sha256"] for case in previous["cases"] for role in ("reference", "replacement"))
    buckets = defaultdict(list)
    for line in payload.splitlines():
        row = json.loads(line)
        if (row["split"] != "test" or row["sha256"] in excluded_hashes
                or row["corpus"] == "esc50" and not row["esc10"]):
            continue
        buckets[row["corpus"], row["label"]].append(row)
    cases = []
    for corpus in ("esc50", "fsdd"):
        labels = sorted(label for source, label in buckets if source == corpus)
        if len(labels) != 10 or any(len(buckets[corpus, label]) < per_label for label in labels):
            raise ValueError(f"expected ten held-out labels and {per_label} available recordings per label")
        for index, label in enumerate(labels):
            replacement = labels[(index + 1) % len(labels)]
            primary = sorted(buckets[corpus, label], key=lambda row: order("primary", row["id"]))[:per_label]
            alternatives = list(buckets[corpus, replacement])
            for row in primary:
                challenger = min(
                    (item for item in alternatives if corpus == "fsdd" or item["group_id"] != row["group_id"]),
                    key=lambda item: order(row["id"], item["id"]),
                )
                if exclude:
                    alternatives.remove(challenger)
                other = [value for value in labels if value not in {label, replacement}]
                decoys = sorted(other, key=lambda value: order(row["id"], value))[:2]
                choices = sorted([label, replacement, *decoys], key=lambda value: order("option:" + row["id"], value))
                cases.append({
                    "id": row["id"], "corpus": corpus, "prompt": question_for(corpus, choices),
                    "reference": row, "replacement": challenger,
                    "reference_letter": LETTERS[choices.index(label)],
                    "replacement_letter": LETTERS[choices.index(replacement)],
                })
    report = {"schema": SCHEMA, "inventory_sha256": expected_sha256, "cases": cases}
    if exclusion_receipts:
        report["excluded_manifest_sha256"] = exclusion_receipts
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return {"manifest_sha256": digest(out.read_bytes()), "case_count": len(cases)}


def read_span(asset: dict, root: Path, embed_pcm):
    import numpy as np

    from training_suite.training.audio_bridge_data import _read_resampled

    path = (root / asset["audio"]).resolve(strict=True)
    if not path.is_relative_to(root) or digest(path.read_bytes()) != asset["sha256"]:
        raise ValueError("auditory source recording does not match its frozen hash")
    waveform = _read_resampled(path)
    pcm = (np.clip(waveform, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    span = embed_pcm(pcm, Event())
    if span is None:
        raise RuntimeError("the frozen recording produced no native acoustic span")
    return span


def answer(runtime, prompt: str, span, limit: int) -> dict:
    start = time.monotonic()
    try:
        turn, = runtime.run_committed_turn(
            [{"role": "user", "content": prompt}], media=span, speak=False, max_new_tokens=limit,
        )
    except (ValueError, RuntimeError) as exc:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA error" in str(exc):
            raise
        return {"error_type": type(exc).__name__, "letter": None}
    text = turn.text.strip()
    return {
        "text": text, "letter": text if not turn.calls and re.fullmatch("[ABCD]", text) else None,
        "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
    }


def summarize(records: list[dict]) -> dict:
    counts = defaultdict(Counter)
    for record in records:
        count = counts[record["corpus"]]
        reference, replacement = (record[key]["letter"] for key in ("reference", "replacement"))
        ref_ok = reference == record["reference_letter"]
        rep_ok = replacement == record["replacement_letter"]
        count["pairs"] += 1
        count["reference_correct"] += ref_ok
        count["replacement_correct"] += rep_ok
        count["both_correct"] += ref_ok and rep_ok
        count["valid_choice_changed"] += reference is not None and replacement is not None and reference != replacement
        count["question_only_reference_correct"] += record["question_only"]["letter"] == record["reference_letter"]
        count["invalid_responses"] += sum(record[key]["letter"] is None for key in ("reference", "replacement", "question_only"))
    return {corpus: dict(values) for corpus, values in sorted(counts.items())}


def run(args) -> dict:
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile
    from training_suite.sophon_runtime import NativeTurnRuntime

    payload = args.manifest.read_bytes()
    if digest(payload) != args.manifest_sha256:
        raise ValueError("auditory grounding cases changed")
    manifest = json.loads(payload)
    if manifest["schema"] != SCHEMA or not manifest["cases"] or args.max_new_tokens <= 0:
        raise ValueError("invalid grounding manifest or generation budget")
    identity = {
        "manifest_sha256": args.manifest_sha256, "profile_sha256": digest(args.profile.read_bytes()),
        "artifact_id": args.artifact_id, "max_new_tokens": args.max_new_tokens,
    }
    root = {"esc50": args.esc50.resolve(strict=True), "fsdd": args.fsdd.resolve(strict=True)}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.out / "replay.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        setup = args.out / "inputs.json"
        if setup.exists() and json.loads(setup.read_text()) != identity:
            raise ValueError("saved auditory cases have different inputs")
        if not setup.exists():
            _write_json(setup, identity)
        backplane, embed_pcm, metadata = load_acoustic_stack(read_profile(args.profile), args.cuda_memory_limit_mib)
        runtime = NativeTurnRuntime(backplane)
        args.ready.touch(exist_ok=False)
        receipts = []
        for index, case in enumerate(manifest["cases"]):
            name = args.out / f"case-{index:04d}.json"
            case_digest = digest(json.dumps(case, sort_keys=True).encode())
            if name.exists():
                receipt = json.loads(name.read_text())
                if receipt["case_sha256"] != case_digest:
                    raise ValueError(f"saved auditory case changed: {case['id']}")
            else:
                receipt = {key: case[key] for key in ("id", "corpus", "reference_letter", "replacement_letter")}
                receipt["case_sha256"] = case_digest
                for condition in ("reference", "replacement", "question_only"):
                    span = None if condition == "question_only" else read_span(case[condition], root[case["corpus"]], embed_pcm)
                    receipt[condition] = answer(runtime, case["prompt"], span, args.max_new_tokens)
                _write_json(name, receipt)
            receipts.append(receipt)
        summary = {"identity": identity, "runtime": metadata, "counts": summarize(receipts)}
        _write_json(args.out / "summary.json", summary)
        return summary


def compare(args) -> dict:
    """Verify the input identity and compare a connector change on the same cohort."""
    from training_suite.sophon_native_server import read_profile

    payload = args.manifest.read_bytes()
    manifest = json.loads(payload)
    manifest_sha256 = digest(payload)
    if manifest["schema"] != SCHEMA or manifest_sha256 != args.manifest_sha256:
        raise ValueError("auditory comparison requires the frozen manifest")
    cases = manifest["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("auditory comparison requires a complete cohort of unique cases")

    def lane(out, profile):
        summary_bytes = (out / "summary.json").read_bytes()
        summary = json.loads(summary_bytes)
        identity = summary["identity"]
        if identity["profile_sha256"] != digest(profile.read_bytes()) or identity["manifest_sha256"] != manifest_sha256:
            raise ValueError("auditory replay profile or cohort differs from the comparison")
        rows = []
        for index, case in enumerate(cases):
            row = json.loads((out / f"case-{index:04d}.json").read_text())
            if (row["case_sha256"] != digest(json.dumps(case, sort_keys=True).encode())
                    or any(row[key] != case[key] for key in ("id", "corpus", "reference_letter", "replacement_letter"))):
                raise ValueError(f"auditory replay case identity differs: {case['id']}")
            rows.append(row)
        if len(list(out.glob("case-*.json"))) != len(cases) or summarize(rows) != summary["counts"]:
            raise ValueError("auditory replay summary differs from the complete case receipts")
        return summary, rows, digest(summary_bytes)

    baseline_config, candidate_config = read_profile(args.baseline_profile), read_profile(args.candidate_profile)
    baseline_path, candidate_path = str(baseline_config.pop("connector")), str(candidate_config.pop("connector"))
    if baseline_config != candidate_config or baseline_path == candidate_path:
        raise ValueError("paired auditory profiles must differ only in the connector")
    baseline, left, baseline_digest = lane(args.baseline, args.baseline_profile)
    candidate, right, candidate_digest = lane(args.candidate, args.candidate_profile)
    if (baseline["runtime"] != candidate["runtime"]
            or baseline["identity"]["max_new_tokens"] != candidate["identity"]["max_new_tokens"]):
        raise ValueError("paired auditory runs must retain native placement and generation budget")
    controls = ("text", "letter", "error_type")
    differences = []
    for a, b in zip(left, right, strict=True):
        same_control = all(a["question_only"].get(key) == b["question_only"].get(key) for key in controls)
        row = {"id": a["id"], "corpus": a["corpus"], "case_sha256": a["case_sha256"],
               "same_question_only_answer": same_control}
        for name, receipt in (("baseline", a), ("candidate", b)):
            row[name] = {condition: receipt[condition]["letter"] for condition in ("reference", "replacement", "question_only")}
        differences.append(row)
    report = {"scope": "frozen same-question audio substitutions with visible answer letters",
              "manifest_sha256": manifest_sha256, "max_new_tokens": baseline["identity"]["max_new_tokens"],
              "baseline": {"counts": baseline["counts"], "connector": baseline_path, "summary_sha256": baseline_digest},
              "candidate": {"counts": candidate["counts"], "connector": candidate_path, "summary_sha256": candidate_digest},
              "question_only_unchanged": sum(row["same_question_only_answer"] for row in differences),
              "cases": differences}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("freeze")
    prep.add_argument("--inventory", type=Path, required=True)
    prep.add_argument("--inventory-sha256", required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--per-label", type=int, default=8)
    prep.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    live = sub.add_parser("run")
    for name in ("manifest", "profile", "ready", "esc50", "fsdd", "out"):
        live.add_argument(f"--{name}", type=Path, required=True)
    live.add_argument("--manifest-sha256", required=True)
    live.add_argument("--artifact-id", required=True)
    live.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    live.add_argument("--max-new-tokens", type=int, default=16)
    paired = sub.add_parser("compare")
    for name in ("manifest", "baseline", "baseline-profile", "candidate", "candidate-profile", "out"):
        paired.add_argument(f"--{name}", type=Path, required=True)
    paired.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.inventory, args.inventory_sha256, args.out,
                        per_label=args.per_label, exclude=args.exclude_manifest)
    elif args.command == "run":
        result = run(args)
    else:
        result = compare(args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
