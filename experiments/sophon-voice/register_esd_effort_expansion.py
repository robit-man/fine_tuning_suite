"""Register fresh matched ESD scripts for fitting and a separate optimizer check."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest


BANDS = {"short": (5, 7), "long": (8, 16)}
QUOTAS = {"train": {"short": 10, "long": 2}, "optimizer-validation": {"short": 16, "long": 2}}
STYLES = ("neutral", "anger", "happiness", "sadness", "surprise")


def reference_script_digests(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "script_sha256" and isinstance(item, str):
                yield item
            elif key in {"text", "text_verbatim", "exact_reply", "caller_request"} and isinstance(item, str) and item.strip():
                try:
                    yield transcript_digest(item)
                except ValueError:
                    continue
            elif isinstance(item, (list, dict)):
                yield from reference_script_digests(item)
    elif isinstance(value, list):
        for item in value:
            yield from reference_script_digests(item)


def allocate_scripts(choices):
    """Allocate unique scripts, allowing earlier slots to move when choices overlap."""
    owners = {}

    def place(slot, seen):
        for script in choices[slot]:
            if script in seen:
                continue
            seen.add(script)
            previous = owners.get(script)
            if previous is None or place(previous, seen):
                owners[script] = slot
                return True
        return False

    for slot in sorted(choices, key=lambda item: (len(choices[item]), item)):
        if not place(slot, set()):
            raise ValueError(f"Insufficient unused matched scripts for {slot[:3]}")
    return {slot: script for script, slot in owners.items()}


def build_registration(fit, held, sources, inventory, independent, parents, excluded, fit_pin, held_pin,
                       *, quotas=None, bands=None, label="esd4x"):
    if (fit.get("phase") is not None or held.get("phase") != "optimizer-validation"
            or fit["inputs"] != held["inputs"] or inventory["revision"] != sources["revision"]):
        raise ValueError("The two control plans must share the same pinned paired ESD source")
    readers = {"train": {case["actor"] for case in fit["cases"]},
               "optimizer-validation": {case["actor"] for case in held["cases"]}}
    protected_readers = {case["speaker"] for cohort in independent["cohorts"].values() for case in cohort}
    fitting_domain = set(sources["speaker_splits"]["train"])
    if (not all(readers.values()) or readers["train"] & readers["optimizer-validation"]
            or (readers["train"] | readers["optimizer-validation"]) & protected_readers
            or not (readers["train"] | readers["optimizer-validation"]) <= fitting_domain):
        raise ValueError("Fitting and optimizer readers must remain disjoint from each other and independent qualification")
    protected = set(reference_script_digests([fit["cases"], held["cases"], sources["cases"], independent,
                                               *parents, *excluded]))
    row_group_readers = defaultdict(set)
    for row in inventory["english"]:
        row_group_readers[row["shard"], row["group"]].add(row["speaker_id"])
    role_by_reader = {reader: role for role, speakers in readers.items() for reader in speakers}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in inventory["english"]:
        role = role_by_reader.get(row["speaker_id"])
        if (role is None or row["emotion"] not in STYLES
                or not row_group_readers[row["shard"], row["group"]] <= readers[role]):
            continue
        script = transcript_digest(row["transcript"])
        if script not in protected:
            grouped[row["speaker_id"], script][row["emotion"]].append(row)
    pairs = {(speaker, script): {style: rows[style][0] for style in STYLES}
             for (speaker, script), rows in grouped.items()
             if rows.keys() == set(STYLES) and all(len(takes) == 1 for takes in rows.values())}

    quotas = QUOTAS if quotas is None else quotas
    bands = BANDS if bands is None else bands
    namespace = "esd-effort-expansion" if label == "esd4x" else label
    choices = {}
    for role, counts in quotas.items():
        speakers = readers[role]
        for speaker in sorted(speakers):
            for band, count in counts.items():
                lower, upper = bands[band]
                texts = [script for (reader, script), takes in pairs.items() if reader == speaker
                         and lower <= len(takes["neutral"]["transcript"].split()) <= upper]
                texts.sort(key=lambda script: sha256(f"{namespace}/{role}/{speaker}/{band}/{script}".encode()).digest())
                for ordinal in range(1, count + 1):
                    choices[role, speaker, band, ordinal] = texts
    allocated = allocate_scripts(choices)
    registrations = {}
    for role in quotas:
        speakers = readers[role]
        cases = []
        for (split, reader, band, ordinal), script in sorted(allocated.items()):
            if split != role:
                continue
            takes = pairs[reader, script]
            alias = "fit" if split == "train" else "held"
            cases.append({"id": f"{label}-{alias}-{reader}-{band}-{ordinal:02d}", "speaker": reader, "split": split,
                          "text": takes["neutral"]["transcript"], "script_sha256": script, "word_band": band, "takes": takes})
        train_count = len(cases) if role == "train" else 0
        registrations[role] = {
            "scope": "Fresh ESD paired scripts. Registration reads metadata only.",
            "revision": inventory["revision"], "inventory_sha256": sources["inventory_sha256"],
            "style_order": list(STYLES), "source_fitting_plan_sha256": fit_pin, "source_held_plan_sha256": held_pin,
            "readers": sorted(speakers), "protected_script_count": len(protected), "held_audio_accessed": False,
            "mixed_role_row_groups_excluded": True,
            "training_triplets": train_count, "training_takes": train_count * len(STYLES), "cases": cases,
        }
    return registrations


def register(run, fit_pin, held_pin, out):
    fit = read_pinned(run / "plan/search.json", fit_pin)
    held = read_pinned(run / "held/plan/search.json", held_pin)
    assets = {name: read_pinned(Path(fit["inputs"][name]["path"]), fit["inputs"][name]["sha256"])
              for name in ("sources", "hold")}
    source = assets["sources"]
    parents = {Path(path): read_pinned(Path(path), sha) for path, sha in source["parent_registrations"].items()}
    original, = (path for path in parents if (path.parent / "inventory.json").is_file())
    inventory_path = original.parent / "inventory.json"
    inventory = read_pinned(inventory_path, source["inventory_sha256"])
    excluded = [read_pinned(Path(path), pin) for data in parents.values()
                for path, pin in data.get("excluded_receipts", {}).items()]
    result = build_registration(fit, held, source, inventory, assets["hold"], list(parents.values()), excluded, fit_pin, held_pin)
    out.mkdir(mode=0o700)
    write_json(out / "registration.json", result["train"])
    write_json(out / "optimizer-registration.json", result["optimizer-validation"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fit-plan-sha256", required=True)
    parser.add_argument("--held-plan-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    register(args.run, args.fit_plan_sha256, args.held_plan_sha256, args.out)
