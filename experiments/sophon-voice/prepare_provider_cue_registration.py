"""Register compact provider cues without changing the spoken benchmark lines."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from voice_parity_requests import COMPACT_REFERENCE_INPUT, REFERENCE_ROUTES, reference_requests


def run(args):
    original = read_pinned(args.registration, args.registration_sha256)
    cues = read_pinned(args.cues, args.cues_sha256)
    if original.get("reference_input") is not None:
        raise ValueError("Use the original spoken benchmark registration")
    if set(cues) != {row["family"] for row in original["cases"].values()}:
        raise ValueError("Register a provider cue decision for every existing family")
    corrected = {**original, "reference_input": COMPACT_REFERENCE_INPUT,
                 "prior_registration_sha256": args.registration_sha256, "reference_cues_sha256": args.cues_sha256,
                 "cases": {ident: {**case, "reference_cues": cues[case["family"]]} for ident, case in original["cases"].items()}}
    for route in REFERENCE_ROUTES:
        reference_requests(corrected, "", route)
    args.out.mkdir(mode=0o700)
    path = args.out / "registration.json"
    write_json(path, corrected)
    pin = digest(path)
    for route in REFERENCE_ROUTES:
        write_json(args.out / f"{route}.json", reference_requests(corrected, pin, route))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--cues", type=Path, required=True)
    parser.add_argument("--cues-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
