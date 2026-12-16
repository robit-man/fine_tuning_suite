"""Measure paired-phase targets inside independently timed speech laughter."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_packet_residual import BANDS, low_mel_db, phase_features, protecting_frames
from fit_e2_packet_waveform import records
from fit_e2_phase_phone_preservation import fitting_corpus, load_phase_phone_fit, phase_teachers, reference_example, seed_examples
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes, render_with_excitation
from native_hift_source import prepare_native_source
from replay_e2_excitation_exchange import word_clocks
from replay_e2_packet_residual import replay_packetwise
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, bounds, compare_fixed_joins, cue_bounds, fixed_join_measures, measures, packet_modulation
from training_suite.training.sophon_voice.latent_targets import _wav


def word_interior_frames(item, anchors, time, edge_seconds, neighbor_seconds):
    prefix, marked = item["tagged"].split("<laughter>", 1)
    phrase = marked.split("</laughter>", 1)[0]
    first = len(words(prefix))
    indices = range(first, first + len(words(phrase)))
    interior = torch.zeros_like(time, dtype=torch.bool)
    edges = torch.zeros_like(interior)
    for index in indices:
        if index not in anchors:
            continue
        ctc, whisper = (bounds(anchors[index], clock) for clock in ("ctc", "whisper"))
        start, stop = max(ctc[0], whisper[0]), min(ctc[1], whisper[1])
        interior |= (time >= start + edge_seconds) & (time < stop - edge_seconds)
        for a, b in zip(ctc, whisper, strict=True):
            edges |= (time >= min(a, b) - edge_seconds) & (time < max(a, b) + edge_seconds)
    other_words = {index: span for index, span in anchors.items() if index not in indices}
    return interior & ~edges & ~protecting_frames(other_words, time, neighbor_seconds)


def apply_teacher_mask(teacher, mask):
    weights = mask.to(dtype=teacher.mel.dtype)
    kernel = weights.new_tensor([1., 2., 3., 2., 1.])[None, None] / 9.
    taper = weights * F.conv1d(weights[None, None], kernel, padding=2)[0, 0]
    corrected = teacher.mel.clone()
    corrected[:BANDS] += teacher.residual * taper
    return corrected


def load_optimizer(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    fields = ("policy_sha256", "origin_sha256", "target_sha256")
    if any(fit.get(key) != getattr(args, key) for key in fields) or fit.get("hift_excitation") != "stock":
        raise ValueError("Use the fixed-excitation checkpoint and its original primary archive")
    for name, keys in (("fitting_inventory", ("sources", "rows")), ("phase_plan", ("cohorts",))):
        checksum = f"{name}_sha256"
        parent_path = getattr(args, f"parent_{name}", None)
        if fit[checksum] == getattr(args, checksum):
            continue
        if parent_path is None:
            raise ValueError("Provide the original manifest when auditing an expanded fitting corpus")
        parent = read_pinned(parent_path, fit[checksum])
        expanded = read_pinned(getattr(args, name), getattr(args, checksum))
        if any(expanded[key][:len(parent[key])] != parent[key] for key in keys):
            raise ValueError("The expanded optimizer manifests must retain all original records")
    original, target = records(args.root, args.target_sha256, ("optimize",))
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    corpus = fitting_corpus(args, original, identity)
    origins = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    teachers = phase_teachers(args, corpus, seed_examples(args.root, args.origin, origins, original, policy), policy)
    return policy, fit, identity, corpus, teachers


def overlap_corpus(corpus, archive):
    archive = archive.resolve() if archive is not None else None
    selected = [take for take in corpus if take[2]["cue"] == "laugh on words" and (archive is None or archive == take[0])]
    if not selected:
        raise ValueError("The registered optimizer source contains no speech laughter")
    return selected


def trial_masks(teacher, item, anchors, policy, edge_seconds):
    times = (torch.arange(teacher.mel.shape[-1]) + .5) * HOP / SAMPLE_RATE
    seconds = len(times) * HOP / SAMPLE_RATE
    window = cue_bounds(item, anchors, seconds)
    cue = torch.zeros_like(teacher.learn)
    before = None
    if window is not None:
        cue = (times >= window[0]) & (times < window[1])
        before = packet_modulation(low_mel_db(teacher.mel), *window)
    interior = word_interior_frames(item, anchors, times, edge_seconds, policy["word_margin_s"]) & cue
    improvement = teacher.info["teacher_improvement_db"]
    passes = (before is not None and improvement is not None and before >= policy["min_stock_pulse_db"]
              and improvement >= policy["teacher_improvement_db"])
    expanded = teacher.learn | (interior & passes)
    return window, before, cue, interior, expanded


@torch.no_grad()
def audit(args):
    torch.set_num_threads(2)
    policy, fit, _, corpus, teachers = load_optimizer(args)
    model = load_phase_phone_fit(args.fit, fit)
    rows = []
    for archive, row, item, anchors in overlap_corpus(corpus, args.archive):
        teacher = teachers[archive, row["id"]]
        window, before, cue, interior, expanded = trial_masks(teacher, item, anchors, policy, args.edge_seconds)
        eligible = 0 < int(expanded.sum()) and before is not None
        current = replay_packetwise(model, teacher.mel[None], 1.)[0]
        branches = {"legacy_target": apply_teacher_mask(teacher, teacher.learn),
                    "interior_target": apply_teacher_mask(teacher, expanded), "current_fit": current}
        change = ({name: packet_modulation(low_mel_db(mel), *window) - before for name, mel in branches.items()}
                  if eligible else {})
        new_mask = expanded & ~teacher.learn
        scores = model.support_logits(phase_features(teacher.mel[None]))[0].sigmoid()
        activity = {label: scores[mask].tolist() for label, mask in (
            ("legacy_target", teacher.learn), ("interior_target", new_mask), ("guarded_outside_cue", teacher.preserve & ~cue))}
        rows.append({"id": row["id"], "archive": str(archive), "stock_mel_sha256": row["sha256"],
                     "cue_frames": int(cue.sum()), "legacy_target_frames": int(teacher.learn.sum()),
                     "guarded_cue_frames": int((cue & teacher.preserve).sum()),
                     "word_interior_frames": int(interior.sum()), "new_target_frames": int(new_mask.sum()),
                     "stock_pulse_db": before, "mel_pulse_delta_db": change, "detector_probabilities": activity})
    supported = [row for row in rows if row["mel_pulse_delta_db"]]
    medians = {name: median(row["mel_pulse_delta_db"][name] for row in supported)
               for name in ("legacy_target", "interior_target", "current_fit")} if supported else {}
    detector = {}
    for label in ("legacy_target", "interior_target", "guarded_outside_cue"):
        values = [value for row in rows for value in row["detector_probabilities"][label]]
        detector[label] = {"frames": len(values), "median": median(values) if values else None,
                           "above_0_9": sum(value >= .90 for value in values)}
    write_json(args.out, {"scope": "Fitting-only signed mel phase target support inside tagged speech laughter",
                         "fit_sha256": args.fit_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
                         "phase_plan_sha256": args.phase_plan_sha256, "edge_seconds": args.edge_seconds,
                         "rows": rows, "median_mel_pulse_changes_db": medians, "detector_activity": detector})


@torch.no_grad()
def replay(args):
    policy, fit, identity, corpus, teachers = load_optimizer(args)
    audit_receipt = read_pinned(args.mel_audit, args.mel_audit_sha256)
    if any(audit_receipt[key] != getattr(args, key) for key in (
            "fit_sha256", "fitting_inventory_sha256", "phase_plan_sha256", "edge_seconds")):
        raise ValueError("Native comparison must use the predeclared mel audit and word margin")
    audit_rows = {(Path(row["archive"]), row["id"]): row for row in audit_receipt["rows"]}
    overlap = overlap_corpus(corpus, args.archive)
    if set(audit_rows) != {(archive, row["id"]) for archive, row, _, _ in overlap}:
        raise ValueError("Replay every registered optimizer case with laughter during speech")
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    prepare_native_source(core.hift)
    model = load_phase_phone_fit(args.fit, fit)
    context = args.out / "context"
    context.mkdir(parents=True)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(overlap)})
    clips, clock_rows = [], []
    for index, (archive, row, item, anchors) in enumerate(overlap, 1):
        key = row["id"]
        clip = f"{index:03d}-{key}"
        teacher = teachers[archive, key]
        example = reference_example(engine, core.hift, row, item, anchors, archive, policy)
        if not torch.equal(teacher.mel, example.mel[0].cpu()) or row["sha256"] != audit_rows[archive, key]["stock_mel_sha256"]:
            raise ValueError("The teacher must use the original audited mel and PCM")
        window, _, _, _, expanded = trial_masks(teacher, item, anchors, policy, args.edge_seconds)
        if int((expanded & ~teacher.learn).sum()) != audit_rows[archive, key]["new_target_frames"]:
            raise ValueError("Word-interior target support changed since the preregistered audit")
        arms = {"current-fit": replay_packetwise(model, teacher.mel[None], 1.)[0],
                "legacy-target": apply_teacher_mask(teacher, teacher.learn),
                "interior-target": apply_teacher_mask(teacher, expanded)}
        stock_path = context / f"{clip}-stock.wav"
        stock_path.hardlink_to(archive / "render" / f"{key}.wav")
        stock = {"id": stock_path.stem, "script": clip, "arm": "stock", "text": item["text"], "file": stock_path.name,
                 "waveform_sha256": row["waveform_sha256"], "samples": len(example.stock),
                 "vocoder_joins": emitted_joins(example.windows, len(example.stock))}
        clock_rows.append(stock)
        stock_acoustics = measures(args.out, stock, window)
        stock_joins = fixed_join_measures(args.out, stock)
        results = {}
        for arm, mel in arms.items():
            features = mel[None].to(engine.dev)
            pcm = pcm16_bytes(render_with_excitation(core.hift, features, example.windows))
            if len(pcm) != 2 * len(example.stock) or pcm != pcm16_bytes(render_with_excitation(core.hift, features, example.windows)):
                raise ValueError("Every fixed-source target replay must be repeatable on the original sample clock")
            path = context / f"{clip}-{arm}.wav"
            _wav(path, pcm)
            reading = {**stock, "id": path.stem, "arm": arm, "file": path.name, "waveform_sha256": digest(path)}
            clock_rows.append(reading)
            candidate = measures(args.out, reading, window)
            results[arm] = {**compare_fixed_joins(stock_joins, fixed_join_measures(args.out, reading)),
                            "cue_delta_db": (candidate["cue_packet_db"] - stock_acoustics["cue_packet_db"]
                                             if stock_acoustics.get("cue_packet_db") is not None else None),
                            "cue_level_delta_db": (candidate["cue_loudness_db"] - stock_acoustics["cue_loudness_db"]
                                                   if stock_acoustics.get("cue_loudness_db") is not None else None)}
        clips.append({"id": clip, "archive": str(archive), "archive_id": key, "arms": results,
                      "new_target_frames": int((expanded & ~teacher.learn).sum())})
        print(f"complete {index}/{len(overlap)} {key}", flush=True)
    summary = {}
    for arm in ("current-fit", "legacy-target", "interior-target"):
        rows = [clip["arms"][arm] for clip in clips]
        cues = [row["cue_delta_db"] for row in rows if row["cue_delta_db"] is not None]
        changed = [clip["arms"][arm]["cue_delta_db"] for clip in clips
                   if clip["new_target_frames"] and clip["arms"][arm]["cue_delta_db"] is not None]
        summary[arm] = {"clips": len(rows), "measurable_cues": len(cues), "median_cue_delta_db": median(cues) if cues else None,
                        "median_cue_delta_on_new_targets_db": median(changed) if changed else None,
                        "median_fixed_join_peak_delta_db": median(row["peak_delta_db"] for row in rows),
                        "median_fixed_join_prominence_delta_db": median(row["prominence_delta_db"] for row in rows),
                        "added_step_outliers": sum(row["added_step_outliers"] for row in rows),
                        "join_step_opportunities": sum(row["supported_steps"] for row in rows)}
    write_json(context / "summary.json", {"scope": "Fitting-only fixed-excitation replay of paired-phase word-interior targets",
               "fit_sha256": args.fit_sha256, "mel_audit_sha256": args.mel_audit_sha256,
               "fitting_inventory_sha256": args.fitting_inventory_sha256, "phase_plan_sha256": args.phase_plan_sha256,
               "rows": clock_rows, "clips": clips, "summary": summary})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("audit", "replay"):
        cmd = commands.add_parser(command)
        for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "out"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
        for name in ("target-sha256", "origin-sha256", "policy-sha256", "fitting-inventory-sha256", "phase-plan-sha256", "fit-sha256"):
            cmd.add_argument(f"--{name}", required=True)
        for name in ("parent-fitting-inventory", "parent-phase-plan", "archive"):
            cmd.add_argument(f"--{name}", type=Path)
        cmd.add_argument("--edge-seconds", type=float, required=True)
        if command == "replay":
            for name in ("audit", "model", "upstream", "mel-audit"):
                cmd.add_argument(f"--{name}", type=Path, required=True)
            cmd.add_argument("--mel-audit-sha256", required=True)
            cmd.add_argument("--memory-mib", type=int, required=True)
            cmd.add_argument("--gpu", required=True)
    for command in ("prepare", "score"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--root", type=Path, required=True)
        cmd.add_argument("--render-sha256", required=True)
    args = cli.parse_args()
    if args.command in ("audit", "replay") and (not isfinite(args.edge_seconds) or args.edge_seconds <= 0.):
        cli.error("Use a finite positive word boundary margin")
    if args.command == "audit":
        audit(args)
    elif args.command == "replay":
        replay(args)
    else:
        word_clocks(args.root, read_pinned(args.root / "context/summary.json", args.render_sha256), args.command)
