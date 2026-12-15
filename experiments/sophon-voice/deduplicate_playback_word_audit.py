"""Score identical recordings once while retaining every registered comparison."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from shard_playback_word_audit import run


def validated_cases(catalog, pin):
    cases = read_pinned(catalog, pin)["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Use a complete catalog with distinct comparison IDs")
    root = catalog.parent.resolve()
    for case in cases:
        source = (root / case["file"]).resolve(strict=True)
        if not source.is_relative_to(root) or digest(source) != case["waveform_sha256"]:
            raise ValueError(f"The registered waveform changed: {case['id']}")
    return cases


def group_cases(cases):
    representatives, aliases = {}, {}
    for case in cases:
        # Preserve every recognizer input and result field other than the case identity and path.
        identity = json.dumps({name: value for name, value in case.items() if name not in ("id", "file")},
                              sort_keys=True, ensure_ascii=False)
        aliases[case["id"]] = representatives.setdefault(identity, case)["id"]
    return list(representatives.values()), aliases


def reproduce_rows(cases, unique, aliases):
    rows = {row["id"]: row for row in unique["rows"]}
    if rows.keys() != set(aliases.values()) or len(rows) != len(unique["rows"]):
        raise ValueError("The recognizer receipt needs one row for every equivalent input group")
    result = []
    for case in cases:
        row = rows[aliases[case["id"]]]
        if row["input_sha256"] != case["waveform_sha256"]:
            raise ValueError(f"The recognition receipt changed its input: {case['id']}")
        result.append({**row, "id": case["id"]})
    return result


def audit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use explicit CPU scope for the frozen word audit")
    cases = validated_cases(args.catalog, args.catalog_sha256)
    representatives, aliases = group_cases(cases)
    reduced_catalog = args.catalog.with_name(f".{args.out.stem}-unique-inputs.json")
    unique_path = args.out.with_name(f"{args.out.stem}-unique.json")
    evidence_path = args.out.with_name(f"{args.out.stem}-equivalent-inputs.json")
    for path in (reduced_catalog, unique_path, args.out, evidence_path):
        if path.exists():
            raise FileExistsError(path)
    write_json(reduced_catalog, {"cases": representatives})
    pin = digest(reduced_catalog)
    print(f"Recognizing {len(representatives)} distinct inputs for {len(cases)} registered comparisons", flush=True)
    run(reduced_catalog, pin, args.asr, args.asr_sha256, unique_path, args.workers)
    unique_pin = digest(unique_path)
    unique = read_pinned(unique_path, unique_pin)
    if unique["catalog_sha256"] != pin or unique["asr_model_sha256"] != args.asr_sha256:
        raise ValueError("The unique-input recognition receipt changed its catalog or model")
    validated_cases(args.catalog, args.catalog_sha256)
    rows = reproduce_rows(cases, unique, aliases)
    write_json(args.out, {**unique, "catalog_sha256": args.catalog_sha256, "rows": rows})
    write_json(evidence_path, {"registered_catalog_sha256": args.catalog_sha256, "registered_cases": len(cases),
                               "unique_catalog_sha256": pin, "unique_cases": len(representatives),
                               "unique_receipt_sha256": unique_pin, "receipt_sha256": digest(args.out),
                               "representative_by_case": aliases})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("catalog", "asr", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("catalog-sha256", "asr-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=3)
    audit(parser.parse_args())
