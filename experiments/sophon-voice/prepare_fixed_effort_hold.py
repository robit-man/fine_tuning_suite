"""Freeze the unused optimizer panel and gate access on both fixed-frame word clocks."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from prepare_fresh_native_effort import asset, checked_inventory
from search_native_effort import SELECTION, read_asset


CANDIDATE = "fixed-frame"


def reserve(parent, parent_pin, search_path, search_pin, registry_path, registry_pin, original, original_pin, out):
    old_plan = read_pinned(parent, parent_pin)
    fixed = read_pinned(search_path, search_pin)
    registry = read_pinned(registry_path, registry_pin)
    reservation = read_pinned(original, original_pin)
    old = old_plan["inputs"]
    if (fixed["selection"] != SELECTION or fixed["optimizer_validation_audio_opened"] is not False
            or reservation["current_fitting_search_sha256"] != parent_pin
            or reservation["previous_expanded_optimizer_sha256"] != old["closed_optimizer"]["sha256"]
            or registry["fresh_optimizer_registration_sha256"] != old["closed_optimizer"]["sha256"]
            or reservation["style_order"] != ["neutral", *old_plan["styles"]]):
        raise ValueError("The fixed-frame candidate requires the unopened original optimizer reservation")
    independent = read_asset(old["hold"])
    cases = checked_inventory(reservation, registry, independent, old_plan["styles"])
    previous = [*old_plan["cases"], *read_asset(old["prior_optimizer"])["cases"], *read_asset(old["closed_optimizer"])["cases"]]
    occupied = {row["script_sha256"] for row in previous}
    fitting = read_asset(old["expanded_source"])["cases"]
    occupied_groups = {(take["shard"], take["group"]) for row in fitting for take in row["takes"].values()}
    if ({row["script_sha256"] for row in cases.values()} & occupied or
            {(take["shard"], take["group"]) for row in cases.values() for take in row["takes"].values()} & occupied_groups or
            set(reservation["readers"]) & {row["actor"] for row in old_plan["cases"]}):
        raise ValueError("The new fixed-frame optimizer panel overlaps original fitting or prior validation")
    write_json(out, {"optimizer_audio_opened": False, "cases": len(cases), "readers": reservation["readers"],
                     "potential_styles": fixed["styles"], "parent": asset(parent, parent_pin),
                     "search": asset(search_path, search_pin), "registry": asset(registry_path, registry_pin),
                     "reservation": asset(original, original_pin), "independent": old["hold"], "calibration": old["calibration"],
                     "guarded": old["guarded"], "audit": old["audit"]})


def authorize(args):
    reservation = read_pinned(args.metadata, args.metadata_sha256)
    fixed = read_asset(reservation["search"])
    decision = read_pinned(args.decision, args.decision_sha256)
    acoustic = read_pinned(args.acoustic, decision["acoustic_sha256"])
    manifest = args.acoustic.parent / "render/summary.json"
    clips = read_pinned(manifest, acoustic["render_sha256"])
    known = {row["id"]: row for row in clips["rows"]}
    styles = decision["updated_styles"]
    if (not styles or len(set(styles)) != len(styles) or set(styles) - set(reservation["potential_styles"])
            or reservation["optimizer_audio_opened"] is not False
            or decision["search_sha256"] != acoustic["search_sha256"] or decision["search_sha256"] != reservation["search"]["sha256"]
            or fixed["selection"] != SELECTION or acoustic["zero_misses"] or len(known) != clips["replay_exact"]
            or known.keys() != fixed["trials"].keys() or acoustic["cases"] != len(fixed["cases"])):
        raise ValueError("Only a sealed, passing fixed-frame fitting decision can release held audio")
    for name, path, field in (("ctc", args.ctc, "input_sha256"), ("whisper", args.whisper, "catalog_sha256")):
        scored = read_pinned(path, decision["word_receipts"][name])
        if scored[field] != acoustic["word_inputs"][name] or scored["device"] != "cpu":
            raise ValueError("Held access requires both frozen CPU word clocks on the selected original waveforms")
    strengths = {str(grade) for grade in fixed["strengths"]}
    for style in styles:
        result = decision["lexical"][style][CANDIDATE]
        comparisons = result["word_clocks"]
        if (decision["selected"][style] != CANDIDATE or CANDIDATE not in acoustic["shortlist"][style]
                or acoustic["duration_misses"][style][CANDIDATE] or result["passed"] is not True
                or comparisons.keys() != {"ctc", "whisper"}
                or any(values.keys() != strengths or any(row["words"] <= 0 or row["trial_edits"] > row["baseline_edits"]
                       for row in values.values()) for values in comparisons.values())):
            raise ValueError(f"The full acoustic and word gates did not pass in {style}")
    if digest(args.checkpoint) != fixed["checkpoint_sha256"]:
        raise ValueError("The original decoder checkpoint has changed")
    for name in ("parent", "registry", "reservation", "independent"):
        read_asset(reservation[name])
    write_json(args.out, {"optimizer_audio_opened": False, "cases": reservation["cases"], "styles": styles,
                          "readers": reservation["readers"], "reservation": reservation["reservation"],
                          "audit": reservation["audit"], "calibration": reservation["calibration"], "guarded": reservation["guarded"],
                          "decoder_checkpoint": asset(args.checkpoint, fixed["checkpoint_sha256"]),
                          "fitting_decision": asset(args.decision, args.decision_sha256),
                          "metadata": asset(args.metadata, args.metadata_sha256)})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    before = commands.add_parser("reserve")
    after = commands.add_parser("authorize")
    for name in ("parent", "search", "registry", "reservation"):
        before.add_argument(f"--{name}", type=Path, required=True)
        before.add_argument(f"--{name}-sha256", required=True)
    for name in ("metadata", "decision", "acoustic", "ctc", "whisper", "checkpoint"):
        after.add_argument(f"--{name}", type=Path, required=True)
    after.add_argument("--metadata-sha256", required=True)
    after.add_argument("--decision-sha256", required=True)
    for command in (before, after):
        command.add_argument("--out", type=Path, required=True)
    before.set_defaults(operation="reserve")
    after.set_defaults(operation="authorize")
    args = parser.parse_args()
    if args.operation == "reserve":
        reserve(args.parent, args.parent_sha256, args.search, args.search_sha256, args.registry, args.registry_sha256,
                args.reservation, args.reservation_sha256, args.out)
    else:
        authorize(args)


if __name__ == "__main__":
    main()
