"""Fit signed Talker advance controls against words timed on emitted speech."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from audit_opening_breath import digest, read_pinned, write_json


PROBES = {"stock": 0., "negative16": -.16, "negative04": -.04, "positive04": .04, "positive16": .16}


def register(args):
    from fit_graded_residual_gain import fitting_inputs

    source = read_pinned(args.source_fit, args.source_fit_sha256)
    targets = read_pinned(args.targets, args.targets_sha256)
    captured = read_pinned(args.joint_capture, targets["capture_sha256"])
    inputs, identity = fitting_inputs(args, source)
    references = {case["id"]: (root, case, stock) for root, case, stock, _, _ in inputs}
    by_case = {row["id"]: row for row in captured["rows"]}
    stock_indices = {}
    for root, prefix in ((args.original, ""), (args.supplement, "additional_")):
        mels = read_pinned(root / "mels/summary.json", source[f"{prefix}mels_sha256"])
        archive = read_pinned(root / "capture/summary.json", mels["capture_summary_sha256"])
        archived_source = read_pinned(root / "capture/source.json", mels["capture_source_sha256"])
        if archived_source["waveform_seed"] != "run_seed_plus_zero_based_panel_index":
            raise ValueError("Use the archived utterance seeds for matching training speech")
        stock_indices[root] = {row["id"]: archived_source["seed"] + index
                               for index, row in enumerate(archive["rows"])}

    cases = []
    for row in targets["rows"]:
        if not row["targets"]:
            continue
        root, case, stock = references[row["id"]]
        if (case["split"] != "train" or case["style"] != row["cue"]
                or case["text_sha256"] != row["script_sha256"] or not stock["native_replay_exact"]
                or row["stock"] != by_case[case["id"]]["takes"]["stock"]
                or row["stock"]["sha256"] != stock["waveform_sha256"]):
            raise ValueError("Use distinct registered fitting speech and its exact native stock reference")
        values = by_case[case["id"]]["targets"]
        for word in row["targets"]:
            expected = values[str(word["word_index"])][2:]
            differences = [right - left for left, right in expected]
            if differences != [word["ctc_delta_ms"], word["whisper_delta_ms"]]:
                raise ValueError("Paired duration targets must reproduce the registered timing observations")
        cases.append({"id": case["id"], "cue": case["style"], "text": case["text"],
                      "family": case["text_sha256"], "seed": stock_indices[root][stock["id"]],
                      "stock_sha256": stock["waveform_sha256"], "targets": row["targets"]})
    if (len({case["id"] for case in cases}) != len(cases) or len(cases) != targets["accepted_cases"]
            or sum(len(case["targets"]) for case in cases) != targets["accepted_words"]):
        raise ValueError("The emitted fitting cohort must preserve the complete timing registration")
    write_json(args.out, {"scope": "Fitting-only signed strong-minus-light timing",
                         "targets_sha256": args.targets_sha256, "source_fit_sha256": args.source_fit_sha256,
                         "voice_sha256": identity["voice_sha256"], "audit_sha256": identity["audit_sha256"],
                         "upstream_commit": identity["upstream_commit"], "probes": PROBES, "cases": cases})


def capture(args):
    import torch

    from fit_signed_native_advance import approved_model
    from training_suite.training.sophon_voice.advance import controls_digest
    from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest

    plan = read_pinned(args.plan, args.plan_sha256)
    audit, spec = approved_model(args)
    if (plan["audit_sha256"] != args.audit_sha256 or plan["voice_sha256"] != audit["conditioning"]["sha256"]
            or plan["upstream_commit"] != audit["source_revision"] or plan["probes"] != PROBES):
        raise ValueError("The signed probes must use the registered decoder, voice and original Talker")
    panel, controls, seeds = [], {}, {}
    for arm, amount in PROBES.items():
        command = torch.zeros(spec.d + 1)
        command[-1] = amount
        for case in plan["cases"]:
            key = f"{case['id']}-{arm}"
            panel.append((key, "en", case["text"]))
            controls[key] = command
            seeds[key] = case["seed"]
    delivery = dict.fromkeys(controls)
    identity = {key: plan[key] for key in ("voice_sha256", "audit_sha256", "upstream_commit")}
    identity.update({"weight_storage": "host_embeddings_native_graph_precision",
                     "probe_plan_sha256": args.plan_sha256, "advance_controls_sha256": controls_digest(controls),
                     "delivery_panel_sha256": delivery_panel_digest(delivery, seeds)})
    output = capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
                             seed=20261215, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
                             max_audio_hours=.5, track_cursors=True, track_advance=True, independent_render_phase=True,
                             advance_controls=controls, advance_lookahead=spec.LA, restore_advance_phase=True,
                             advance_mode="transport", delivery_conditions=delivery, case_seeds=seeds)
    if output["completed"] != output["replay_exact"] or output["completed"] != len(panel):
        raise ValueError("Every signed probe must reproduce its emitted PCM on native replay")


def audit_stock(args):
    from numpy import array_equal
    from safetensors.numpy import load_file

    from fit_graded_residual_gain import fitting_inputs

    plan = read_pinned(args.plan, args.plan_sha256)
    source = read_pinned(args.source_fit, plan["source_fit_sha256"])
    inputs, _ = fitting_inputs(args, source)
    archived = {case["id"]: (root, take) for root, case, take, _, _ in inputs}
    _, native = catalog(args.root, plan, args.plan_sha256, args.capture_sha256)
    report = {}
    for case in plan["cases"]:
        case_id, key = case["id"], f"{case['id']}-stock"
        root, old = archived[case_id]
        take = native[key]
        if case["stock_sha256"] != old["waveform_sha256"]:
            raise ValueError("A signed timing probe has a different registered stock reference")
        exact = take["waveform_sha256"] == old["waveform_sha256"]
        if not exact:
            previous = root / "capture" / f"{old['id']}.safetensors"
            current = args.root / "capture" / f"{key}.safetensors"
            if (digest(previous) != old["latent_sha256"] or digest(current) != take["latent_sha256"]
                    or any(old[field] != take[field] for field in ("text_alignment", "native_adapter_plans", "advance_dynamics"))
                    or old["native_decoder_batches"] == take["native_decoder_batches"]
                    or not array_equal(load_file(previous)["frames"], load_file(current)["frames"])):
                raise ValueError(f"Stock waveform drift outside decoder scheduling for {case_id}")
        report[case_id] = {"archive_exact": exact, "archive_sha256": old["waveform_sha256"],
                           "probe_sha256": take["waveform_sha256"],
                           **({"difference": "decoder_batch_schedule"} if not exact else {})}
    write_json(args.out, {"plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256, "cases": report})


def catalog(root, plan, plan_sha256, capture_sha256):
    capture = read_pinned(root / "capture/summary.json", capture_sha256)
    source_path = root / "capture/source.json"
    source = read_pinned(source_path, digest(source_path))
    if source["probe_plan_sha256"] != plan_sha256:
        raise ValueError("The captured speech must bind the signed timing plan")
    take_ids = {f"{case['id']}-{arm}": case for case in plan["cases"] for arm in plan["probes"]}
    native = {row["id"]: row for row in capture["rows"]}
    if native.keys() != take_ids.keys() or len(native) != len(capture["rows"]):
        raise ValueError("Account for every registered probe and stock control")
    records = {}
    for key, take in native.items():
        case, file = take_ids[key], f"capture/{key}.wav"
        if (take["tagged_text"] != case["text"] or not take["native_replay_exact"]
                or digest(root / file) != take["waveform_sha256"]):
            raise ValueError(f"The original waveform or reference text changed: {key}")
        records[key] = {"id": key, "text": case["text"], "file": file, "samples": take["replay_samples"],
                        "waveform_sha256": take["waveform_sha256"], "sample_rate_hz": 24000,
                        "language": "en", "max_arrival_gap_ms": None}
    return records, native


def stage_clocks(args):
    from fit_emitted_cadence import stage

    plan = read_pinned(args.plan, args.plan_sha256)
    records, _ = catalog(args.root, plan, args.plan_sha256, args.capture_sha256)
    stage(args.root, records)


def measured_case(case, clocks, native):
    from score_signed_native_advance import bounds

    stock_id = f"{case['id']}-stock"
    stock_edits, stock_words, _ = clocks[stock_id]
    targets = {word["word_index"]: [word["ctc_delta_ms"], word["whisper_delta_ms"]] for word in case["targets"]}
    reference_words = targets.keys() & stock_words.keys()
    baseline = native[stock_id]["text_alignment"]["pre_step_cursors"]
    measurements = {}
    for arm in PROBES:
        key = f"{case['id']}-{arm}"
        edits, timed, _ = clocks[key]
        indices = sorted(reference_words & timed.keys())
        differences = []
        for index in indices:
            movement = []
            for clock in ("ctc", "whisper"):
                stock_start, stock_end = bounds(stock_words[index], clock)
                start, end = bounds(timed[index], clock)
                movement.append(1000. * ((end - start) - (stock_end - stock_start)))
            differences.append(movement)
        desired = [targets[index] for index in indices]
        errors = [mean(abs(actual[axis] - target[axis]) for actual, target in zip(differences, desired, strict=True))
                  for axis in (0, 1)] if indices and len(indices) == len(reference_words) else None
        measurements[arm] = {
            "additional_word_checks": sum(a > b for a, b in zip(edits, stock_edits, strict=True)),
            "dropped_common_words": len(stock_words.keys() - timed.keys()),
            "cursor_changed": native[key]["text_alignment"]["pre_step_cursors"] != baseline,
            "supported_words": len(indices), "mean_absolute_error_ms": errors,
            "indices": indices, "movement_ms": differences,
        }
    return {**case, "measurements": measurements}


def summary(rows, choice):
    pairs = [(row, row["measurements"][choice(row)]) for row in rows]
    by_family = defaultdict(list)
    for row, result in pairs:
        if result["mean_absolute_error_ms"] is not None:
            by_family[row["family"]].append(result["mean_absolute_error_ms"])
    values = [result for _, result in pairs]
    averages = None
    if values and all(value["mean_absolute_error_ms"] is not None for value in values):
        averages = [mean(mean(error[axis] for error in family) for family in by_family.values()) for axis in (0, 1)]
    return {"cases": len(rows), "clock_mae_ms": averages,
            "additional_word_checks": sum(value["additional_word_checks"] for value in values),
            "dropped_common_words": sum(value["dropped_common_words"] for value in values),
            "cursor_changes": sum(value["cursor_changed"] for value in values),
            "registered_words": sum(len(row["targets"]) for row in rows),
            "supported_words": sum(value["supported_words"] for value in values)}


def improves(candidate, stock):
    return (candidate["clock_mae_ms"] is not None and stock["clock_mae_ms"] is not None
            and not candidate["additional_word_checks"] and not candidate["dropped_common_words"]
            and all(value < base - 1e-6 for value, base in zip(candidate["clock_mae_ms"], stock["clock_mae_ms"], strict=True)))


def select(rows):
    stock = summary(rows, lambda _: "stock")
    scores = {arm: summary(rows, lambda _, name=arm: name) for arm in PROBES if arm != "stock"}
    return min((arm for arm, values in scores.items() if improves(values, stock)),
               key=lambda arm: (sum(scores[arm]["clock_mae_ms"]), abs(PROBES[arm]), arm), default="stock")


def measured_rows(root, plan, plan_sha256, capture_sha256, audit, cases):
    from compare_native_expression import verified_word_clocks, word_catalog

    records, native = catalog(root, plan, plan_sha256, capture_sha256)
    if (records != word_catalog(root) or audit["plan_sha256"] != plan_sha256
            or audit["capture_sha256"] != capture_sha256
            or audit["cases"].keys() != {row["id"] for row in plan["cases"]}):
        raise ValueError("The recognizers must use the full signed response inventory")
    clocks = verified_word_clocks(root, records)
    rows = [measured_case(case, clocks, native) for case in cases]
    for row in rows:
        row["archive_exact"] = audit["cases"][row["id"]]["archive_exact"]
    return rows


def reuse_rows(args, plan):
    if not args.reuse:
        if "expanded_registration_sha256" in plan:
            raise ValueError("The expanded fit must reuse the original measured fitting cases")
        return [], None
    path, checksum = args.reuse
    root = Path(path)
    expansion = read_pinned(args.root / "expansion.json", plan["expanded_registration_sha256"])
    prior_fit = read_pinned(root / "fit.json", checksum)
    prior_pin = prior_fit["plan_sha256"]
    original = read_pinned(root / "plan.json", prior_pin)
    if (prior_pin != expansion["initial_plan_sha256"] or prior_fit["clock_evidence_sha256"] != digest(root / "clock-evidence.sha256")
            or any(original[key] != plan[key] for key in ("probes", "voice_sha256", "audit_sha256", "source_fit_sha256"))):
        raise ValueError("Reuse only the original capture, configuration and completed word clocks")
    reused = expansion["reused_cases"]
    prior_ids = {case["id"] for case in original["cases"]}
    if prior_ids != reused.keys() or prior_ids & {case["id"] for case in plan["cases"]}:
        raise ValueError("Each prior case must be reused exactly once")
    for case in original["cases"]:
        current = reused[case["id"]]
        current_words = {word["word_index"]: word for word in current["targets"]}
        if (any(case[field] != current[field] for field in ("id", "cue", "text", "family", "seed", "stock_sha256"))
                or any(current_words.get(word["word_index"]) != word for word in case["targets"])):
            raise ValueError("Expanded labels must preserve all original case and word identities")
    audit = read_pinned(root / "stock-audit.json", prior_fit["stock_audit_sha256"])
    rows = measured_rows(root, original, prior_pin, prior_fit["capture_sha256"], audit, reused.values())
    return rows, checksum


def fit(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.stock_audit, args.stock_audit_sha256)
    rows, reused_sha256 = reuse_rows(args, plan)
    rows.extend(measured_rows(args.root, plan, args.plan_sha256, args.capture_sha256, audit, plan["cases"]))
    styles = defaultdict(list)
    for row in rows:
        if row["archive_exact"]:
            styles[row["cue"]].append(row)
    reports, commands = {}, {}
    for style, examples in styles.items():
        families = {row["family"] for row in examples}
        folds = {family: select([row for row in examples if row["family"] != family])
                 for family in sorted(families)} if len(families) > 1 else {family: "stock" for family in families}
        baseline = summary(examples, lambda _: "stock")
        held = summary(examples, lambda row: folds[row["family"]])
        arm = select(examples) if improves(held, baseline) else "stock"
        reports[style] = {"folds": folds, "omitted_family": held, "stock": baseline, "selected": arm}
        commands[style] = PROBES[arm]
    write_json(args.out, {"scope": "Signed Talker timing fit on measured word-level PCM",
                         "plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256,
                         "stock_audit_sha256": args.stock_audit_sha256,
                         "reused_fit_sha256": reused_sha256,
                         "clock_evidence_sha256": digest(args.root / "clock-evidence.sha256"),
                         "admitted": any(commands.values()), "strong_transport_offsets": commands, "styles": reports,
                         "probes": {arm: summary(rows, lambda _, name=arm: name) for arm in PROBES}, "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for callback, paths, hashes in (
        (register, ("original", "supplement", "source-fit", "joint-capture", "targets", "out"), ("source-fit", "targets")),
        (capture, ("audit", "model", "upstream", "out", "plan"), ("audit", "plan")),
        (audit_stock, ("root", "plan", "original", "supplement", "source-fit", "out"), ("plan", "capture")),
        (stage_clocks, ("root", "plan"), ("plan", "capture")),
        (fit, ("root", "plan", "stock-audit", "out"), ("plan", "capture", "stock-audit")),
    ):
        command = modes.add_parser(callback.__name__)
        for name in paths:
            command.add_argument(f"--{name}", type=Path, required=True)
        for name in hashes:
            command.add_argument(f"--{name}-sha256", required=True)
        if callback is capture:
            command.add_argument("--gpu", required=True)
            command.add_argument("--memory-mib", type=int, required=True)
        elif callback is fit:
            command.add_argument("--reuse", nargs=2, metavar=("PRIOR_RUN", "PRIOR_FIT_SHA256"))
        command.set_defaults(run=callback)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
