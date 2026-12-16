"""Replay omitted-archive E2 readouts using original Talker PCM and excitation."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import wave

import numpy as np
from safetensors.torch import load_file
import torch

from audit_e2_voiced_laugh_targets import load_optimizer
from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_packet_residual import BANDS, phase_features
from fit_e2_phase_phone_preservation import load_phase_phone_fit
from fit_e2_voiced_laugh_support import native_cue_column
from fit_paired_whisper_mel import verified_file
from native_e2_localization import PACKET_FRAMES, SupportReadout, support_features
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from replay_e2_packet_residual import replay_packetwise
from replay_e2_excitation_exchange import lexical_pcm_differences
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, compare_fixed_joins, cue_bounds, fixed_join_measures, measures
from training_suite.training.sophon_voice.latent_targets import _wav


READOUTS = ("packet_history_control", "native_cue_state", "protected_native_cue_state")
ARMS = ("current_fit", *READOUTS)
REFINEMENT = "native_cue_refinement"
TRAINED_REFINEMENT = "trained_native_cue_refinement"
REHEARSED_REFINEMENT = "rehearsed_native_cue_refinement"


def readout_scores(readout, mel, cue, context):
    def scores(left, right):
        phase = phase_features(mel[..., left:right], start=left)
        windows = support_features(phase, context, "packet-history")[0]
        return readout(torch.cat((windows, cue[left:right]), dim=-1)).sigmoid()

    chunks = []
    for left in range(0, mel.shape[-1], PACKET_FRAMES):
        start = max(0, left - context + 1)
        right = min(left + PACKET_FRAMES, mel.shape[-1])
        chunks.append(scores(start, right)[left - start:])
    scores_by_packet = torch.cat(chunks)
    torch.testing.assert_close(scores_by_packet, scores(0, mel.shape[-1]), atol=5e-6, rtol=1e-6)
    if not torch.isfinite(scores_by_packet).all():
        raise ValueError("The archive-disjoint detector produced nonfinite scores")
    return scores_by_packet


def load_readouts(args, detector, corpus):
    by_archive = {}
    for fold in detector["folds"]:
        archive = Path(fold["source"]).resolve()
        if archive in by_archive or set(fold["weights"]) != set(READOUTS):
            raise ValueError("Use one complete set of fold checkpoints for each excluded archive")
        models = {}
        for arm, pinned in fold["weights"].items():
            state = load_file(verified_file(args.detectors.parent, pinned["file"], pinned["sha256"]))
            model = SupportReadout(state["center"], state["spread"])
            model.load_state_dict(state)
            models[arm] = model.eval()
        by_archive[archive] = models
    if by_archive.keys() != {archive for archive, *_ in corpus}:
        raise ValueError("Omitted-archive detectors must cover the exact optimizer cohort")
    return by_archive


def cue_mix(cue):
    """Fade a cue-conditioned correction in and out on the past half-packet clock."""
    frames = PACKET_FRAMES // 2
    signal = cue.T[None]
    return torch.nn.functional.avg_pool1d(torch.nn.functional.pad(signal, (frames - 1, 0)), frames, stride=1)[0, 0]


def apply_cue_refinement(mel, baseline, adjustment, score, cue):
    result = mel.clone()
    result[:, :BANDS] = torch.lerp(baseline[:, :BANDS], mel[:, :BANDS] + adjustment * score, cue_mix(cue))
    return result


def variants(current, readouts, mel, cue, context, arms, specialist=None, rehearsed=None):
    raw_correction = replay_packetwise(current.correction, mel, 1.)[:, :BANDS] - mel[:, :BANDS]
    baseline = replay_packetwise(current, mel, 1.)
    if "current_fit" in arms:
        yield "current_fit", baseline, None
    for arm in (name for name in arms if name != "current_fit"):
        model = readouts["native_cue_state" if arm in (REFINEMENT, TRAINED_REFINEMENT, REHEARSED_REFINEMENT) else arm]
        observed = torch.zeros_like(cue) if arm == "packet_history_control" else cue
        score = readout_scores(model, mel, observed, context)
        if arm in (TRAINED_REFINEMENT, REHEARSED_REFINEMENT):
            base, expert = (baseline, specialist) if arm == TRAINED_REFINEMENT else (
                replay_packetwise(rehearsed[0], mel, 1.), rehearsed[1])
            adjustment = replay_packetwise(expert, mel, 1.)[:, :BANDS] - mel[:, :BANDS]
            candidate = apply_cue_refinement(mel, base, adjustment, score, cue)
        elif arm == REFINEMENT:
            candidate = apply_cue_refinement(mel, baseline, raw_correction, score, cue)
        else:
            candidate = mel.clone()
            candidate[:, :BANDS] += raw_correction * score
        yield arm, candidate, score


def summary(clips, arms):
    result = {}
    for arm in arms:
        rows = [clip["arms"][arm] for clip in clips]
        cues = [row["cue_delta_db"] for row in rows if row["cue_delta_db"] is not None]
        words = [word for row in rows for word in row["word_differences"]]
        result[arm] = {"clips": len(rows), "measurable_cues": len(cues),
                       "median_cue_delta_db": median(cues) if cues else None,
                       "words_outside_cues": len(words),
                       "median_word_delta_percent": median(w["relative_delta_percent"] for w in words) if words else None,
                       "p95_word_delta_percent": float(np.percentile([w["relative_delta_percent"] for w in words], 95))
                       if words else None,
                       "median_join_peak_delta_db": median(row["peak_delta_db"] for row in rows) if rows else None,
                       "median_join_prominence_delta_db": median(row["prominence_delta_db"] for row in rows) if rows else None,
                       "added_step_outliers": sum(row["added_step_outliers"] for row in rows),
                       "join_step_opportunities": sum(row["supported_steps"] for row in rows)}
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    _, fixed_fit, identity, corpus, teachers = load_optimizer(args)
    detector = read_pinned(args.detectors, args.detectors_sha256)
    for field in ("policy_sha256", "phase_plan_sha256", "fitting_inventory_sha256", "native_cue_state_sha256"):
        if detector[field] != getattr(args, field):
            raise ValueError("Cue detectors must use the pinned features, phase plan and optimizer inventory")
    cue_evidence = read_pinned(args.native_cue_state, args.native_cue_state_sha256)
    cues = {(row["source"], row["id"]): row for row in cue_evidence["rows"]}
    if (len(cues) != len(cue_evidence["rows"])
            or cues.keys() != {(str(archive), row["id"]) for archive, row, _, _ in corpus}):
        raise ValueError("Cue features must cover the exact optimizer cohort")
    fold_models = load_readouts(args, detector, corpus)
    current = load_phase_phone_fit(args.fit, fixed_fit)
    selected = (REFINEMENT,) if args.cue_refinement else ARMS
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    replay_cohort(args, engine, core, corpus, teachers, cues, fold_models, current, detector, selected)


@torch.no_grad()
def replay_cohort(args, engine, core, corpus, teachers, cues, fold_models, current, detector, selected, specialist=None,
                  rehearsed=None):
    context = args.out / "context"
    context.mkdir(parents=True)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(corpus)})
    rows, clips = [], []
    for index, (archive, row, item, anchors) in enumerate(corpus, 1):
        key = row["id"]
        script = f"{index:03d}-{key}"
        mel = teachers[archive, key].mel[None]
        cue = native_cue_column(cues[str(archive), key], row, mel.shape[-1])
        source = archive / "render" / f"{key}.wav"
        if digest(source) != row["waveform_sha256"]:
            raise ValueError("The pinned original waveform changed")
        with wave.open(str(source), "rb") as stream:
            expected = stream.readframes(stream.getnframes())
        windows, original = preserve_phase_windows(engine, core.hift, mel.to(engine.dev), row["schedule"], expected)
        exact = pcm16_bytes(render_with_excitation(core.hift, mel.to(engine.dev), windows))
        if exact != expected or len(exact) != mel.shape[-1] * HOP * 2:
            raise ValueError("The stock fixed-excitation path did not reproduce the original continuous PCM")
        reference = np.frombuffer(exact, dtype="<i2").astype(np.float64) / 32768.
        stock_path = context / f"{script}-stock.wav"
        stock_path.hardlink_to(source)
        stock = {"id": stock_path.stem, "script": script, "arm": "stock", "text": item["text"],
                 "file": stock_path.name, "waveform_sha256": row["waveform_sha256"], "samples": len(original),
                 "vocoder_joins": emitted_joins(windows, len(original))}
        rows.append(stock)
        cue_window = cue_bounds(item, anchors, len(original) / SAMPLE_RATE)
        source_measures = measures(args.out, stock, cue_window)
        source_joins = fixed_join_measures(args.out, stock)
        arms = {}
        for arm, features, scores in variants(current, fold_models[archive], mel, cue, detector["context_frames"],
                                              selected, specialist, rehearsed):
            pcm = pcm16_bytes(render_with_excitation(core.hift, features.to(engine.dev), windows))
            if len(pcm) != len(exact):
                raise ValueError("The detector changed the native PCM length")
            path = context / f"{script}-{arm}.wav"
            _wav(path, pcm)
            reading = {**stock, "id": path.stem, "arm": arm, "file": path.name, "waveform_sha256": digest(path)}
            rows.append(reading)
            measured = measures(args.out, reading, cue_window)
            candidate = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.
            arms[arm] = {**compare_fixed_joins(source_joins, fixed_join_measures(args.out, reading)),
                         "cue_delta_db": measured["cue_packet_db"] - source_measures["cue_packet_db"]
                         if source_measures.get("cue_packet_db") is not None else None,
                         "cue_level_delta_db": measured["cue_loudness_db"] - source_measures["cue_loudness_db"]
                         if source_measures.get("cue_loudness_db") is not None else None,
                         "word_differences": lexical_pcm_differences(reference, candidate, anchors, item["cue"], cue_window),
                         "detector_activations": int((scores >= .5).sum()) if scores is not None else None}
        clips.append({"id": script, "archive": str(archive), "archive_id": key, "cue": item["cue"], "arms": arms})
        print(f"complete {index}/{len(corpus)} {key}", flush=True)
    write_json(context / "summary.json", {
        "scope": "Archive-disjoint detector replay with shared frozen residual on optimizer speech",
        "fit_sha256": args.fit_sha256, "detectors_sha256": args.detectors_sha256,
        "specialist_fit_sha256": getattr(args, "specialist_fit_sha256", None),
        "fitting_inventory_sha256": args.fitting_inventory_sha256, "gain": 1.,
        "rows": rows, "clips": clips, "summary": summary(clips, selected),
        "by_archive": {archive: summary([clip for clip in clips if clip["archive"] == archive], selected)
                       for archive in dict.fromkeys(clip["archive"] for clip in clips)},
        "speech_laughter": summary([clip for clip in clips if clip["cue"] == "laugh on words"], selected)})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "parent-fitting-inventory",
                 "parent-phase-plan", "native-cue-state", "detectors", "audit", "upstream", "model", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("target", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "native-cue-state", "detectors"):
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--cue-refinement", action="store_true")
    run(cli.parse_args())
