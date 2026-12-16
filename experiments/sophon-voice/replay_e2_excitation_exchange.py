"""Measure the effect of exchanging native excitation on E2 optimizer speech."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import verified_word_clocks, word_catalog
from fit_e2_packet_waveform import records
from fit_e2_phase_phone_preservation import fitting_corpus, load_phase_phone_fit, phase_teachers, reference_example, seed_examples
from fit_emitted_cadence import stage
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes, render_with_excitation
from native_hift_source import prepare_native_source, render_native_source
from replay_e2_packet_residual import replay_packetwise
from score_e2_packet_lookahead import SAMPLE_RATE, catalog, compare_fixed_joins, cue_bounds, fixed_join_measures, fresh_catalog, measures, pcm16, verify_clock_settings
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = ("mel-and-excitation", "mel-only", "excitation-only")
LOW_BAND = butter(3, (25, 110), fs=SAMPLE_RATE, btype="bandpass", output="sos")


def render_exchange(hift, original, corrected, windows):
    """Keep the exact original schedule and exchange only the two component inputs."""
    regenerated = {}

    def observe(window, excitation):
        regenerated[id(window)] = excitation

    combined = pcm16_bytes(render_native_source(hift, corrected, windows, observe_excitation=observe))
    candidate_windows = [[replace(window, excitation=regenerated[id(window)]) for window in batch] for batch in windows]
    if pcm16_bytes(render_with_excitation(hift, corrected, candidate_windows)) != combined:
        raise ValueError("Recorded regenerated excitation must exactly replay the corrected PCM")
    return {"mel-and-excitation": combined,
            "mel-only": pcm16_bytes(render_with_excitation(hift, corrected, windows)),
            "excitation-only": pcm16_bytes(render_with_excitation(hift, original, candidate_windows))}


def lexical_pcm_differences(reference, candidate, anchors, cue, window):
    differences = []
    for index, anchor in anchors.items():
        start, end = anchor["start_s"], anchor["end_s"]
        if cue != "plain" and (window is None or (start < window[1] and end > window[0])):
            continue
        samples = slice(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
        original = reference[samples]
        changed = candidate[samples]
        stock_rms = float(np.sqrt(np.mean(original ** 2)))
        if stock_rms < .0001:
            continue
        difference_rms = float(np.sqrt(np.mean((changed - original) ** 2)))
        changed_rms = float(np.sqrt(np.mean(changed ** 2)))
        differences.append({"index": index, "overlap_ms": 1000. * (end - start),
                            "relative_delta_percent": 100. * difference_rms / stock_rms,
                            "level_delta_db": float(20. * np.log10(max(changed_rms, 1e-6) / stock_rms))})
    return differences


def summarize(arms, details):
    summary = {}
    for arm in arms:
        rows = [reading["arms"][arm] for reading in details]
        pulses = [row["cue_delta_db"] for row in rows if row["cue_delta_db"] is not None]
        words = [word for row in rows for word in row["word_differences"]]
        summary[arm] = {"clips": len(rows), "measurable_target_cues": len(pulses),
                        "median_cue_delta_db": median(pulses),
                        "median_fixed_join_peak_delta_db": median(row["peak_delta_db"] for row in rows),
                        "median_fixed_join_prominence_delta_db": median(row["prominence_delta_db"] for row in rows),
                        "added_step_outliers": sum(row["added_step_outliers"] for row in rows),
                        "join_step_opportunities": sum(row["supported_steps"] for row in rows),
                        "words_outside_cues": len(words),
                        "word_median_relative_delta_percent": median(word["relative_delta_percent"] for word in words),
                        "word_median_absolute_level_delta_db": median(abs(word["level_delta_db"]) for word in words)}
    return summary


@torch.no_grad()
def replay(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    decision = read_pinned(args.fit / "calibration/selection.json", args.selection_sha256)
    calibration = read_pinned(args.fit / "calibration/context/summary.json", decision["render_sha256"])
    bound_fields = ("policy_sha256", "target_sha256", "origin_sha256", "fitting_inventory_sha256", "phase_plan_sha256")
    if (not decision["eligible"] or decision["split"] != "calibration" or calibration["fit_sha256"] != args.fit_sha256
            or any(fit[field] != getattr(args, field) for field in bound_fields)):
        raise ValueError("Use the unchanged calibrated checkpoint, gain and original fitting archive")
    admitted, = [arm for arm in calibration["residual_arms"] if arm["id"] == decision["candidate"]]
    gain = admitted["strength"]
    original, target = records(args.root, args.target_sha256, ("optimize",))
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    corpus = fitting_corpus(args, original, identity)
    paired = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    teachers = phase_teachers(args, corpus, seed_examples(args.root, args.origin, paired, original, policy), policy)
    model = load_phase_phone_fit(args.fit, fit)
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    prepare_native_source(core.hift)
    context = args.out / "context"
    context.mkdir(parents=True)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(corpus)})
    details, clock_rows = [], []
    for index, (archive, row, item, anchors) in enumerate(corpus, 1):
        key = row["id"]
        clip = f"{index:03d}-{key}"
        teacher = teachers[archive, key]
        example = reference_example(engine, core.hift, row, item, anchors, archive, policy)
        mel = example.mel.cpu()
        if not torch.equal(mel[0], teacher.mel):
            raise ValueError("Original PCM, corrected mel and phase teacher must share the same fitting case")
        corrected = replay_packetwise(model, mel, gain).to(engine.dev)
        stock_path = context / f"{clip}-stock.wav"
        stock_path.hardlink_to(archive / "render" / f"{key}.wav")
        geometry = {"samples": len(example.stock), "vocoder_joins": emitted_joins(example.windows, len(example.stock))}
        stock = {"id": stock_path.stem, "script": clip, "arm": "stock", "text": item["text"],
                 "file": stock_path.name, "waveform_sha256": row["waveform_sha256"], **geometry}
        reference = pcm16(stock_path, stock["waveform_sha256"])
        if pcm16_bytes(render_with_excitation(core.hift, example.mel, example.windows)) != pcm16_bytes(example.stock):
            raise ValueError("Original excitation and original features changed the exact stock PCM")
        low_stock = sosfiltfilt(LOW_BAND, reference)
        window = cue_bounds(item, anchors, len(reference) / SAMPLE_RATE)
        stock_measures = measures(args.out, stock, window)
        stock_joins = fixed_join_measures(args.out, stock)
        rendered = render_exchange(core.hift, example.mel, corrected, example.windows)
        clock_rows.append(stock)
        arms = {}
        for arm, data in rendered.items():
            if len(data) != len(reference) * 2:
                raise ValueError("Excitation exchange changed the native sample count")
            path = context / f"{clip}-{arm}.wav"
            _wav(path, data)
            reading = {**stock, "id": path.stem, "arm": arm, "file": path.name, "waveform_sha256": digest(path)}
            clock_rows.append(reading)
            measured = measures(args.out, reading, window)
            low_changed = sosfiltfilt(LOW_BAND, pcm16(path, reading["waveform_sha256"]))
            arms[arm] = {**compare_fixed_joins(stock_joins, fixed_join_measures(args.out, reading)),
                         "cue_delta_db": (measured["cue_packet_db"] - stock_measures["cue_packet_db"]
                                          if teacher.learn.any() and stock_measures.get("cue_packet_db") is not None else None),
                         "word_differences": lexical_pcm_differences(low_stock, low_changed, anchors, item["cue"], window)}
        details.append({"id": clip, "archive": str(archive), "archive_id": key, "audio_sha256": row["waveform_sha256"],
                        "cue": item["cue"], "teacher_frames": int(teacher.learn.sum()), "arms": arms})
        print(f"complete {index}/{len(corpus)} {key}", flush=True)
    manifest = {"scope": "Native source exchange on verified optimizer speech", "fit_sha256": args.fit_sha256,
                "selection_sha256": args.selection_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
                "gain": gain, "rows": clock_rows, "clips": details, "summary": summarize(ARMS, details)}
    write_json(context / "summary.json", manifest)


def word_clocks(root, render, action):
    records_by_id, takes = catalog(root, render)
    changed = fresh_catalog(records_by_id, takes)
    if action == "prepare":
        stage(root, changed)
        return
    if word_catalog(root) != changed:
        raise ValueError("Both candidate clocks must use every exchanged PCM recording")
    independent = verified_word_clocks(root, changed)
    arms = tuple(render["summary"])
    archived = {}
    cases = []
    for clip in render["clips"]:
        archive = Path(clip["archive"])
        if archive not in archived:
            stock_catalog = word_catalog(archive)
            verify_clock_settings(root, archive)
            archived[archive] = stock_catalog, verified_word_clocks(archive, stock_catalog)
        stock_catalog, stock_clocks = archived[archive]
        key = clip["archive_id"]
        source = takes[clip["id"], "stock"]
        if any(source[field] != stock_catalog[key][field] for field in ("text", "waveform_sha256", "samples")):
            raise ValueError("Archived word clocks must refer to the exact same original PCM")
        prior_edits, prior_words, _ = stock_clocks[key]
        variants = {}
        for arm in arms:
            row = takes[clip["id"], arm]
            edits, words, _ = independent[row["id"]]
            variants[arm] = {"edits": edits, "added_word_checks": sum(new > old for new, old in zip(edits, prior_edits, strict=True)),
                             "lost_timed_words": len(prior_words.keys() - words.keys())}
        cases.append({"id": clip["id"], "prior_edits": prior_edits, "prior_timed_words": len(prior_words), "arms": variants})
    summary = {arm: {key: sum(case["arms"][arm][key] for case in cases) for key in ("added_word_checks", "lost_timed_words")}
               for arm in arms}
    write_json(root / "word-comparison.json", {"scope": "Independent candidate clocks on the fitting-only source exchange",
               "render_sha256": digest(root / "context/summary.json"), "clips": len(cases), "arms": summary, "cases": cases})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    render_parser = cmds.add_parser("replay")
    for name in ("root", "origin", "model", "audit", "upstream", "policy", "fitting-inventory", "phase-plan", "out", "fit"):
        render_parser.add_argument("--" + name, type=Path, required=True)
    for name in ("gpu", "target-sha256", "origin-sha256", "policy-sha256", "fitting-inventory-sha256", "phase-plan-sha256",
                 "fit-sha256", "selection-sha256"):
        render_parser.add_argument("--" + name, required=True)
    render_parser.add_argument("--memory-mib", type=int, required=True)
    for command in ("prepare", "score"):
        cmd = cmds.add_parser(command)
        cmd.add_argument("--root", type=Path, required=True)
        cmd.add_argument("--render-sha256", required=True)
    args = parser.parse_args()
    if args.command == "replay":
        replay(args)
    else:
        word_clocks(args.root, read_pinned(args.root / "context/summary.json", args.render_sha256), args.command)
