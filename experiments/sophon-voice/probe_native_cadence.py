"""Test learned word and gap timing on exact Sophon decoder mels."""

from argparse import ArgumentParser
from collections import defaultdict
from math import exp, log, log1p
import os
from pathlib import Path
from statistics import mean, median
import sys
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_cadence_targets import GAP_SCALE_S, MIN_POSTERIOR
from prepare_talker_word_alignment import anchors_on_reference


RATE = 24000
HOP = 480
FRAME_SECONDS = HOP / RATE
STRENGTHS = {"half": .5, "local": 1., "strong": 1.5}


def segments(anchors, count):
    """Leave the opening, tail, and spans without matched words at their original rate."""
    spans, used = [], {}
    end, prior = 0, None
    for anchor in anchors:
        index, native = anchor["word_index"], anchor["native"]
        start, stop = (round(native[key] / FRAME_SECONDS) for key in ("start_s", "end_s"))
        if native["posterior_mean"] < MIN_POSTERIOR or not end <= start < stop <= count:
            prior = None
            continue
        if start > end:
            contiguous = prior is not None and index == prior + 1
            spans.append((end, start, "gap" if contiguous else "stock"))
        spans.append((start, stop, "word"))
        used[index] = anchor
        end, prior = stop, index
    if end < count:
        spans.append((end, count, "stock"))
    return spans, used


def frame_targets(spans, amounts, strength):
    lengths, remainder = [], 0.
    gap_scale_frames = GAP_SCALE_S / FRAME_SECONDS
    for start, end, kind in spans:
        original = end - start
        if kind == "stock" or strength * amounts.get(kind, 0.) == 0.:
            lengths.append(original)
            continue
        factor = exp(strength * amounts.get(kind, 0.))
        length = original * factor
        if kind == "gap":
            length += gap_scale_frames * (factor - 1.)
        exact = max(1., length) + remainder
        frames = max(1, round(exact))
        lengths.append(frames)
        remainder = exact - frames
    return lengths


def resize_mel(mel, size):
    from torch.nn.functional import interpolate

    return mel if size == mel.shape[-1] else interpolate(mel, size=size, mode="linear", align_corners=False)


def panel(args, *, cohort="validation"):
    fit = read_pinned(args.fit, args.fit_sha256)
    registration = read_pinned(args.registration, fit["registration_sha256"])
    anchors = read_pinned(args.anchors, fit["anchors_sha256"])
    if (fit["gap_scale_s"] != GAP_SCALE_S or fit["minimum_posterior"] != MIN_POSTERIOR
            or any(axis["selected"] != "style" for axis in fit["axes"].values())):
        raise ValueError("This cadence probe requires the frozen style-specific timing controls")
    paired = {(row["text_sha256"], row["style"], row["speaker_id"], row["native_reference"]): row
              for row in anchors["qualified"]}
    if len(paired) != len(anchors["qualified"]):
        raise ValueError("Cadence reference contains ambiguous same-style reads")
    cases = {}
    for key in registration["groups"][cohort]:
        link = registration["links"][key]
        identity = tuple(link[name] for name in ("text_sha256", "style", "speaker_id", "native_reference"))
        pair = paired[identity]
        reserved = identity[0] in fit["reserved_optimizer_scripts"]
        if pair["split"] != "train" or reserved != (cohort == "validation"):
            raise ValueError(f"Cadence reference crossed its frozen optimizer cohort: {key}")
        amounts = {name: axis["parameters"]["medians"][link["style"]] for name, axis in fit["axes"].items()}
        cases[key] = {"script": identity[0], "style": identity[1], "native": identity[3],
                      "amounts": amounts, "anchors": pair["anchors"]}
    return cases


def render(args):
    from safetensors.torch import load_file
    import numpy as np
    import torch

    from native_delivery_pitch import load_engine
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents

    cases = panel(args)
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    stock = read_pinned(args.stock / "summary.json", args.stock_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    if (source["voice_sha256"] != audit["conditioning"]["sha256"] or source["audit_sha256"] != args.audit_sha256
            or source["sample_rate_hz"] != RATE or source["arm"] != "stock"
            or source["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Cadence must replay the original Talker with its pinned voice and seed")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Cadence replay requires exactly the reserved CUDA UUID")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(20261211)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    indexed = {row["id"]: (index, row) for index, row in enumerate(stock["rows"])}
    captures, results = {}, {}
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()

    def resynthesize(mel, language):
        with torch.no_grad():
            voice = engine.Render(core, language)
            voice.mel_cum = mel
            audio, = engine.EN._hift_batch(core.hift, [(voice, 0, True)])
            pcm = (np.clip(voice.after_wav(audio, 0), -1, 1) * 32767).astype("<i2").tobytes()
        if len(pcm) != 2 * HOP * mel.shape[-1]:
            raise ValueError("Cadence render changed the native mel-to-PCM hop")
        return pcm

    for index, (key, case) in enumerate(cases.items(), 1):
        source_id = case["native"]
        stock_index, row = indexed[source_id]
        if source_id not in captures:
            wav = args.stock / (source_id + ".wav")
            latent = wav.with_suffix(".safetensors")
            if (not row["native_replay_exact"] or digest(wav) != row["waveform_sha256"]
                    or digest(latent) != row["latent_sha256"]):
                raise ValueError(f"Native cadence source changed: {source_id}")
            with wave.open(str(wav), "rb") as archive:
                reference_pcm = archive.readframes(archive.getnframes())
            observed = []

            def capture(hift, windows):
                observed[:] = [windows[-1][0].mel_cum]
                return engine.EN._hift_batch(hift, windows)

            torch.manual_seed(source["seed"] + stock_index)
            frames = load_file(latent, device="cuda")["frames"]
            replay = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                                    row["native_decoder_batches"], vocode=capture)
            if replay != reference_pcm or len(replay) != 2 * row["replay_samples"] or not observed:
                raise ValueError(f"Native stock cadence replay differs: {source_id}")
            captures[source_id] = replay, observed[0], resynthesize(observed[0], row["language"])
        stock_pcm, mel, matched = captures[source_id]
        spans, used = segments(case["anchors"], mel.shape[-1])
        local = {}
        for arm, strength in STRENGTHS.items():
            targets = frame_targets(spans, case["amounts"], strength)
            changed = torch.cat([resize_mel(mel[..., start:end], count)
                                 for (start, end, _), count in zip(spans, targets, strict=True)], dim=-1)
            local[arm] = matched if torch.equal(changed, mel) else resynthesize(changed, row["language"])
        duration = len(local["local"]) // (2 * HOP)
        uniform = matched if duration == mel.shape[-1] else resynthesize(resize_mel(mel, duration), row["language"])
        arms = {}
        for name, pcm in {"stock": stock_pcm, "matched": matched, "uniform": uniform, **local}.items():
            path = args.out / f"{key}-{name}.wav"
            _wav(path, pcm)
            arms[name] = {"file": path.name, "sha256": digest(path), "samples": len(pcm) // 2}
        results[key] = {**case, "anchors": list(used.values()), "arms": arms,
                        "text": row["tagged_text"], "language": row["language"]}
        print(f"progress {index}/{len(cases)} {key}", flush=True)
    write_json(args.out / "renders.json", {"scope": "Offline cadence resynthesis of native Talker mels.",
                                           "source_sha256": digest(Path(__file__)), "fit_sha256": args.fit_sha256,
                                           "voice_sha256": source["voice_sha256"], "exact_stock": len(captures),
                                           "cases": results})


def timing_intervals(record, recognized, lexical):
    aligned = {}
    for arm, result in recognized.items():
        spans = [{**span, "word": token, "posterior_mean": 1.} for span in result["words"] for token in words(span["word"])]
        aligned[arm] = anchors_on_reference(lexical, {"word_spans": spans})
    previous = None
    for index, anchor in sorted((row["word_index"], row) for row in record["anchors"]):
        if any(index not in spans for spans in aligned.values()):
            previous = None
            continue
        spans = {arm: alignment[index] for arm, alignment in aligned.items()}
        spans.update({name: anchor[name] for name in ("human_neutral", "human_directed")})
        intervals = {arm: (span["start_s"], span["end_s"]) for arm, span in spans.items()}
        if all(start < end for start, end in intervals.values()):
            yield "word", index, intervals
        if previous and index == previous[0] + 1:
            gaps = {arm: (previous[1][arm]["end_s"], span["start_s"]) for arm, span in spans.items()}
            if all(start <= end for start, end in gaps.values()):
                yield "gap", index, gaps
        previous = index, spans


def gap_clock(seconds):
    return log1p(seconds / GAP_SCALE_S)


def timing_cases(record, recognized, lexical):
    return [(axis, timing_error({arm: end - start for arm, (start, end) in spans.items()},
                               log if axis == "word" else gap_clock))
            for axis, _, spans in timing_intervals(record, recognized, lexical)]


def timing_error(values, transform):
    human = transform(values.pop("human_directed")) - transform(values.pop("human_neutral"))
    baseline = transform(values["matched"])
    changes = {arm: transform(value) - baseline for arm, value in values.items()}
    return {"error": {arm: abs(change - human) for arm, change in changes.items()}, "changes": changes}


def score(args):
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from audit_native_pitch_retention import normalized_counts
    from score_shared_talker import WaveformScorer
    from training_suite.sophon_speech import MARKUP

    render_panel = read_pinned(args.renders, args.renders_sha256)
    if render_panel["voice_sha256"] != args.voice_sha256:
        raise ValueError("Cadence score requires the original conditioning voice")
    scorer = WaveformScorer(args)
    normalizer = EnglishTextNormalizer({})
    args.ready.touch()
    cache, rows, timing = {}, {}, defaultdict(list)
    total = sum(len(row["arms"]) for row in render_panel["cases"].values())
    done = 0
    for key, case in render_panel["cases"].items():
        reference = MARKUP.sub("", case["text"])
        lexical = words(reference)
        results = {}
        for arm, asset in case["arms"].items():
            file = args.renders.parent / asset["file"]
            checksum = asset["sha256"]
            if digest(file) != checksum:
                raise ValueError(f"Cadence waveform changed: {key}/{arm}")
            identity = checksum, reference, case["language"]
            if identity not in cache:
                value = scorer.score(file, checksum, reference, len(lexical), case["language"],
                                     asset["samples"] / RATE, timestamps=True)
                cache[identity] = {**value, "normalized": normalized_counts(reference, value["transcript"], normalizer)}
            results[arm] = cache[identity]
            done += 1
            print(f"progress {done}/{total} {key}/{arm}", flush=True)
        measured = timing_cases(case, results, lexical)
        for axis, item in measured:
            timing[axis].append(item)
        rows[key] = {"style": case["style"], "script": case["script"], "speech": results, "timing": measured}
    summary = {arm: {"word_edits": sum(row["speech"][arm]["normalized"]["word_edits"] for row in rows.values()),
                     "median_clone_cosine_delta": median(row["speech"][arm]["baked_voice_cosine"] -
                                                         row["speech"]["stock"]["baked_voice_cosine"] for row in rows.values())}
               for arm in next(iter(rows.values()))["speech"]}
    errors = {axis: {"common": len(items), "mean_error": {arm: mean(item["error"][arm] for item in items) for arm in summary},
                     "mean_change": {arm: mean(item["changes"][arm] for item in items) for arm in summary}}
              for axis, items in timing.items()}
    write_json(args.out, {"renders_sha256": args.renders_sha256, "asr_sha256": args.asr_sha256,
                          "speaker_model_sha256": args.speaker_model_sha256, "scope": "Offline native cadence qualification",
                          "word_count": sum(row["speech"]["stock"]["normalized"]["reference_words"] for row in rows.values()),
                          "speech": summary, "timing": errors, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handle, inputs, pinned in (
        ("render", render, ("registration", "anchors", "model", "upstream", "stock"), ("fit", "audit")),
        ("score", score, ("ready",), ("renders", "asr", "voice", "speaker-model")),
    ):
        sub = commands.add_parser(name)
        sub.set_defaults(handle=handle)
        for path in (*inputs, *pinned, "out"):
            sub.add_argument(f"--{path}", type=Path, required=True)
        for path in pinned:
            sub.add_argument(f"--{path}-sha256", required=True)
        if name == "render":
            for option in ("gpu", "stock-source-sha256", "stock-sha256"):
                sub.add_argument(f"--{option}", required=True)
            sub.add_argument("--memory-mib", type=int, required=True)
        else:
            sub.add_argument("--asr-device", required=True, choices=("cpu", "cuda"))
    args = cli.parse_args()
    args.handle(args)
