"""Score free native Talker audio on a frozen panel and baked voice."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from hift_reference_oracle import sha256, verify
from training_suite.evals.transcription import word_error_rate


DEFAULT_ARMS = ("stock", "latent", "latent-and-codec")


def load_runs(comparison, panel, voice_digest, names):
    if (not names or names[0] != "stock" or any(not isinstance(name, str) or not re.fullmatch(r"[a-z0-9-]{1,80}", name)
                                                 for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("the native speech comparison requires distinct registered arms including stock")
    panel_digest = sha256(panel)
    expected = json.loads(panel.read_bytes())
    result = {}
    for name in names:
        directory = comparison / name
        source = json.loads((directory / "source.json").read_bytes())
        observed = json.loads((directory / "summary.json").read_bytes())
        rows = observed["rows"]
        breath_limit = source.get("leading_breath_frames")
        breath_percent = source.get("leading_breath_percent")
        breath_comparison = breath_limit is not None or breath_percent is not None
        if breath_comparison:
            valid_limit = (breath_percent is None and type(breath_limit) is int and breath_limit > 0
                           and name == f"leading-breath-{breath_limit}")
            valid_strength = (breath_limit is None and type(breath_percent) is int and 0 < breath_percent < 100
                              and name == f"leading-breath-strength-{breath_percent}")
            if (not (valid_limit or valid_strength) or source.get("training_arm") != "stock"
                    or source["audit_sha256"] != result["stock"][0]["audit_sha256"]
                    or source["capture_code_sha256"] != result["stock"][0]["capture_code_sha256"]):
                raise ValueError(f"unexpected source for native leading breath comparison: {name}")
        if (source["arm"] != name or source["voice_sha256"] != voice_digest
                or bool(source["overlay_sha256"]) != (name != "stock" and not breath_comparison)
                or source["panel_sha256"] != panel_digest or observed["completed"] != len(expected)
                or observed["replay_exact"] != len(expected)
                or [[row["id"], row["language"], row["tagged_text"]] for row in rows] != expected):
            raise ValueError(f"unexpected voice, input panel or incomplete native audio for {name}")
        result[name] = (source, {row["id"]: row for row in rows})
    compared = ("model", "upstream_commit", "seed", "decoder_steps", "waveform_seed", "sample_rate_hz")
    if any(source[key] != result["stock"][0][key] for source, _ in result.values() for key in compared):
        raise ValueError("native comparison arms differ in frozen speech settings")
    return result


class WaveformScorer:
    """Reuse a frozen recognizer and voice encoder across native waveform comparisons."""

    def __init__(self, args):
        import ctranslate2
        from faster_whisper import WhisperModel
        import numpy as np
        import onnxruntime as ort
        import torch
        from safetensors.torch import load_file

        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if args.asr_device == "cuda":
            if not gpu or not gpu.startswith("GPU-") or "," in gpu or ctranslate2.get_cuda_device_count() != 1:
                raise RuntimeError("the native waveform recognizer requires exactly one broker-scoped GPU")
            self.compute_type = "float16"
        else:
            if gpu != "":
                raise RuntimeError("CPU recognition requires explicit CPU scope")
            self.compute_type = "int8"
        verify(args.asr / "model.bin", args.asr_sha256)
        verify(args.speaker_model, args.speaker_model_sha256)
        verify(args.voice, args.voice_sha256)
        torch.set_num_threads(2)
        self.recognizer = WhisperModel(str(args.asr), device=args.asr_device, compute_type=self.compute_type,
                                       cpu_threads=4, local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.encoder = ort.InferenceSession(str(args.speaker_model), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.encoder.get_inputs()[0].name
        enrollment = load_file(args.voice)["spk.en"].float().reshape(-1).numpy()
        self.enrollment = enrollment / np.linalg.norm(enrollment)

    def score(self, path, waveform_sha256, ground, word_count, language, seconds, *, timestamps):
        import numpy as np
        import torch
        from torchaudio.compliance.kaldi import fbank

        verify(path, waveform_sha256)
        pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                                       "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        waveform = np.frombuffer(pcm, dtype="<f4").copy()
        segments, _ = self.recognizer.transcribe(waveform, language=language, beam_size=2,
                                               condition_on_previous_text=False, vad_filter=False,
                                               word_timestamps=timestamps)
        segments = list(segments)
        transcript = "".join(segment.text for segment in segments).strip()
        features = fbank(torch.from_numpy(waveform[None]), num_mel_bins=80, dither=0, sample_frequency=16_000)
        features -= features.mean(0, keepdim=True)
        encoded, = self.encoder.run(None, {self.input_name: features[None].numpy()})
        encoded = encoded.reshape(-1)
        norm = np.linalg.norm(encoded)
        if encoded.shape != self.enrollment.shape or not np.isfinite(encoded).all() or not norm:
            raise ValueError("speaker score differs from the expected baked embedding representation")
        value = {"transcript": transcript, "word_edits": round(word_error_rate(ground, transcript) * word_count),
                 "baked_voice_cosine": float(self.enrollment @ encoded / norm),
                 "audio_seconds": seconds, "waveform_sha256": waveform_sha256}
        if timestamps:
            value["words"] = [{"word": word.word, "start_s": word.start, "end_s": word.end}
                              for segment in segments for word in (segment.words or [])]
        return value


def score_pair(scorer, args, prompt, captures):
    from training_suite.sophon_speech import MARKUP

    identifier, language, text = prompt
    ground = MARKUP.sub("", text)
    word_count = len(re.findall(r"\w+", ground.casefold()))
    row = {"id": identifier, "reference": ground, "reference_words": word_count, "arms": {}}
    for name, entry in captures.items():
        path = args.comparison / name / f"{identifier}.wav"
        row["arms"][name] = scorer.score(path, entry["waveform_sha256"], ground, word_count, language,
                                         entry["audio_seconds"], timestamps=args.word_timestamps)
    return row


_worker_scorer = None


def start_cpu_worker(args):
    global _worker_scorer
    _worker_scorer = WaveformScorer(args)


def score_cpu_pair(args, prompt, captures):
    return score_pair(_worker_scorer, args, prompt, captures)


def run(args):
    panel = json.loads(args.panel.read_bytes())
    cohorts = json.loads(args.cohorts.read_bytes())
    names = cohorts.get("arms", DEFAULT_ARMS)
    arms = load_runs(args.comparison, args.panel, args.voice_sha256, names)
    workers = getattr(args, "cpu_workers", 1)
    if workers < 1 or (workers > 1 and (args.asr_device != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "")):
        raise ValueError("Multiple scoring workers require explicit CPU scope")
    captures = [{name: cases[prompt[0]] for name, (_, cases) in arms.items()} for prompt in panel]
    completed = {}

    def record(row):
        identifier = row["id"]
        if identifier in completed:
            raise ValueError(f"Duplicate scored prompt: {identifier}")
        completed[identifier] = row
        print(f"{len(completed)}/{len(panel)} {identifier}", flush=True)
        if len(completed) == 1:
            (args.out / "ready").touch()

    if workers == 1:
        scorer = WaveformScorer(args)
        compute_type = scorer.compute_type
        args.out.mkdir(mode=0o700)
        for prompt, inputs in zip(panel, captures, strict=True):
            record(score_pair(scorer, args, prompt, inputs))
    else:
        compute_type = "int8"
        args.out.mkdir(mode=0o700)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=start_cpu_worker, initargs=(args,)) as pool:
            jobs = [pool.submit(score_cpu_pair, args, prompt, inputs)
                    for prompt, inputs in zip(panel, captures, strict=True)]
            try:
                for job in as_completed(jobs):
                    record(job.result())
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
    rows = [completed[prompt[0]] for prompt in panel]
    groups = {}
    for key in ("development_lexical_ids", "fixed_word_playback_ids"):
        selected = [row for row in rows if row["id"] in cohorts[key]]
        if len(selected) != len(cohorts[key]) or not selected:
            raise ValueError("comparison cohort does not match the frozen panel")
        words = sum(row["reference_words"] for row in selected)
        groups[key] = {
            name: {"word_edits": sum(row["arms"][name]["word_edits"] for row in selected),
                   "reference_words": words, "utterances": len(selected),
                   "median_baked_voice_cosine": median(row["arms"][name]["baked_voice_cosine"] for row in selected),
                   "median_audio_seconds": median(row["arms"][name]["audio_seconds"] for row in selected)}
            for name in names
        }
    report = {"voice_sha256": args.voice_sha256, "panel_sha256": sha256(args.panel), "asr_sha256": args.asr_sha256,
              "asr_device": args.asr_device, "asr_compute_type": compute_type, "word_timestamps": args.word_timestamps,
              "speaker_model_sha256": args.speaker_model_sha256, "cohorts": groups,
              "scope": "component waveforms from free native Talker generation", "rows": rows}
    if workers > 1:
        report["asr_cpu_workers"] = workers
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "panel", "cohorts", "voice", "asr", "speaker-model", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("voice-sha256", "asr-sha256", "speaker-model-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--asr-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-workers", type=int, default=1, help="Independent CPU scorers for matched prompts")
    parser.add_argument("--word-timestamps", action="store_true", help="Record independent ASR word boundaries")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
