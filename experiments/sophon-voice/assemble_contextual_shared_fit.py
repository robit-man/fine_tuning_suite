"""Admit a measured inverse-fit arm and assemble the shared Talker training inputs."""

from argparse import ArgumentParser
import os
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import read_rehearsal, split_rows
from prepare_talker_codec_alignment import duration_aligned_cursors


def score_arms(comparison, permitted):
    by_case = {row["id"]: row for row in comparison["records"]}
    results = {}
    for arm in ("stock", "uniform", "word-weighted"):
        cases = [row for row in by_case.values() if row["arm"] == arm and row["anchor_case"] in permitted]
        pairs = [pair for pair in comparison["pair_results"] if pair["arm"] == arm
                 and all(by_case[key]["anchor_case"] in permitted for key in pair["cases"])]
        if ({row["anchor_case"] for row in cases} != permitted or len(cases) != len(permitted)
                or len(pairs) * 2 != len(cases)):
            raise ValueError(f"Missing registered training-only comparison cases for {arm}")
        results[arm] = {"cases": len(cases), "pairs": len(pairs),
                        "correct_pairs": sum(pair["both_roles_supported"] for pair in pairs),
                        "correct_pronunciations": sum(row["consensus"] == "target" for row in cases),
                        "word_edits": {clock: sum(row["lexical"][clock]["edits"] for row in cases)
                                       for clock in ("ctc", "whisper")},
                        "exact_local_words": {clock: sum(row["lexical"][clock]["exact_local_words"] for row in cases)
                                              for clock in ("ctc", "whisper")}}
    stock = results["stock"]
    candidates = [arm for arm in ("uniform", "word-weighted")
                  if results[arm]["correct_pairs"] > stock["correct_pairs"]
                  and all(results[arm]["word_edits"][clock] <= stock["word_edits"][clock]
                          and results[arm]["exact_local_words"][clock] >= stock["exact_local_words"][clock]
                          for clock in stock["word_edits"])]
    selected = max(candidates, default=None,
                   key=lambda arm: (results[arm]["correct_pairs"], results[arm]["correct_pronunciations"],
                                    -sum(results[arm]["word_edits"].values())))
    return selected, results


def read_ref(spec):
    return read_pinned(Path(spec["path"]), spec["sha256"])


def link(source, expected, destination):
    if digest(source) != expected:
        raise ValueError(f"Fitted target checksum changed: {source}")
    os.link(source, destination)


def assemble(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    comparison = read_pinned(args.comparison, args.comparison_sha256)
    inverse = read_pinned(args.inverse, args.inverse_sha256)
    if comparison["fit_sha256"] != args.inverse_sha256:
        raise ValueError("Inverse fit and decoded comparison do not match")
    inputs = registration["inputs"]
    if inverse["selection_sha256"] != inputs["contextual"]["sha256"]:
        raise ValueError("Inverse fit does not match the registered contextual sources")
    new_split = registration["partitions"]
    selected, results = score_arms(comparison, set(new_split["train"]))
    args.out.mkdir()
    write_json(args.out / "admission.json", {
        "scope": "Development target-arm selection using only the registered training readers",
        "registration_sha256": args.registration_sha256, "comparison_sha256": args.comparison_sha256,
        "inverse_sha256": args.inverse_sha256, "arms": results, "selected_arm": selected,
        "held_words": registration["held_words"], "held_cases": new_split["held-words"],
    })
    if selected is None:
        return

    base = read_ref(inputs["broad_targets"])
    base_dir = Path(inputs["broad_targets"]["path"]).parent
    base_split = read_ref(inputs["broad_split"])
    contextual = read_ref(inputs["contextual"])
    context_dir = Path(inputs["contextual"]["path"]).parent
    stock = read_pinned(context_dir / "latent/summary.json", contextual["native_summary_sha256"])
    by_native = {row["id"]: row for row in stock["rows"]}
    by_inverse = {row["id"]: row for row in inverse["rows"]}
    by_case = {row["id"]: row for row in contextual["cases"]}
    combined = {part: base_split["groups"][part] + new_split[part] for part in ("train", "validation")}
    fitted_rows = list(base["rows"])
    for row in fitted_rows:
        file = row["fitted_file"]
        if file != f'{row["pair"]["id"]}.safetensors' or Path(file).name != file:
            raise ValueError("Unexpected broad target filename")
        link(base_dir / file, row["fitted_sha256"], args.out / file)

    for key in new_split["train"] + new_split["validation"]:
        case, native, fitted = by_case[key], by_native[key], by_inverse[key]["arms"][selected]
        file = f"{key}.safetensors"
        native_path = context_dir / case["native_latent"]
        if digest(native_path) != case["latent_sha256"] or digest(Path(case["codec_file"])) != case["codec_file_sha256"]:
            raise ValueError(f"The contextual native or codec target changed for {key}")
        link(args.inverse.parent / fitted["file"], fitted["sha256"], args.out / file)
        clock = duration_aligned_cursors(native["text_alignment"], native["latent_shape"][0], fitted["frames"])
        pair = {"id": key, "speaker": f'libritts-r:{case["reader"]}', "target_frames": fitted["frames"],
                "human_features": case["codec_file"], "human_features_sha256": case["codec_file_sha256"],
                "target_codes": case["code_count"], "text_alignment": clock,
                "compiled_text_file": str(native_path), "compiled_text_sha256": case["latent_sha256"],
                "focus_code_indices": case["word_code_indices"]}
        fitted_rows.append({"pair": pair, "fitted_file": file, "fitted_sha256": fitted["sha256"]})
    pair_path = args.out / "pairs.json"
    write_json(pair_path, [row["pair"] for row in fitted_rows])
    pair_pin = digest(pair_path)
    targets = {"audit_sha256": inputs["audit"]["sha256"], "completed": len(fitted_rows), "pairs_sha256": pair_pin,
               "scope": "Broad supervised speech targets and local phonetic targets for shared training",
               "contextual_registration_sha256": args.registration_sha256, "rows": fitted_rows}
    train_ids = set(combined["train"])
    split = {"pairs_sha256": pair_pin, "groups": combined,
             "train_sources": {row["pair"]["id"]: row["pair"]["human_features_sha256"]
                               for row in fitted_rows if row["pair"]["id"] in train_ids}}
    split_rows(targets, split)
    audit = read_ref(inputs["audit"])
    read_rehearsal(Path(inputs["rehearsal"]["path"]), inputs["rehearsal"]["sha256"], audit, split)
    write_json(args.out / "targets.json", targets)
    write_json(args.out / "split.json", split)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "comparison", "inverse", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "comparison-sha256", "inverse-sha256"):
        parser.add_argument(f"--{name}", required=True)
    assemble(parser.parse_args())
