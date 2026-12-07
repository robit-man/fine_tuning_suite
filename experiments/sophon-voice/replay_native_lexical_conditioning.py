"""Trace E2 hard codes and replay matched code and residual controls."""

import argparse
import importlib
import os
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import verify_capture_model
from fit_talker_code_targets import emit
from replay_saved_talker_frames import prime_renderer, render
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = {
    "fitted-full": (False, True),
    "fitted-code-only": (False, False),
    "human-codes-full": (True, True),
    "human-code-only": (True, False),
}
MEL_ROWS_PER_TALKER_FRAME = 8


def replace_window_codes(predicted, first_frame, labels):
    """Replace target-bearing rows while retaining native gap and tail lookahead."""
    if predicted.ndim != 2 or predicted.shape[0] != 1 or labels.ndim != 1:
        raise ValueError("native E2 window comparison requires one independent utterance")
    indices = torch.arange(predicted.shape[1], device=predicted.device) + 4 * first_frame
    compact = indices - indices // 26
    present = (indices % 26 != 25) & (compact < labels.numel())
    updated = predicted.clone()
    updated[0, present] = labels[compact[present]]
    return updated


class NativeCodecTrace:
    """Capture one native adapter call and isolate its conditioning at emission."""

    def __init__(self, engine, core):
        if core.m2.soft_g != 0 or core.adg is not None:
            raise ValueError("expected the audited hard-code adapter without a captured adapter graph")
        self.engine = engine
        self.adapter = core.m2
        self.labels = None
        self.pending = None
        self.hook = self.adapter.register_forward_hook(self.capture)
        trace = self

        class RenderWithCodecTrace(engine.Render):
            def ad_apply(self, conditioning, plan):
                return super().ad_apply(trace.condition(conditioning, plan), plan)

        engine.Render = RenderWithCodecTrace

    def capture(self, _module, _inputs, result):
        if self.labels is not None:
            if self.pending is not None:
                raise RuntimeError("a native adapter result was not consumed by the single renderer")
            self.pending = result

    def begin(self, labels, arm, *, residual_gain=None, residual_time_gain=None):
        if self.labels is not None or self.pending is not None:
            raise RuntimeError("the previous native conditioning trace is still open")
        substitute, include_residual = ARMS[arm]
        if residual_gain is not None:
            if (not include_residual or residual_gain.shape not in {(1,), (80,)}
                    or residual_gain.device != labels.device
                    or not torch.isfinite(residual_gain).all()
                    or ((residual_gain < 0) | (residual_gain > 1)).any()):
                raise ValueError("residual gain must lie in [0, 1] on the native mel grid")
        if residual_time_gain is not None:
            if (not include_residual or residual_gain is not None or residual_time_gain.ndim != 1
                    or not residual_time_gain.numel() or residual_time_gain.numel() % MEL_ROWS_PER_TALKER_FRAME
                    or residual_time_gain.device != labels.device
                    or not torch.isfinite(residual_time_gain).all()
                    or ((residual_time_gain < 0) | (residual_time_gain > 1)).any()):
                raise ValueError("temporal gain requires one bounded gain per original mel row")
        self.labels = labels
        self.substitute, self.include_residual = substitute, include_residual
        self.gain = residual_gain
        self.time_gain = residual_time_gain
        self.original, self.served = [], []
        self.residual_power = []

    def condition(self, conditioning, plan):
        if self.pending is None or self.labels is None:
            raise RuntimeError("native renderer emitted conditioning without its paired adapter logits")
        logits, released, residual = self.pending
        self.pending = None
        if conditioning.shape != released.shape or conditioning.data_ptr() != released.data_ptr():
            raise RuntimeError("renderer input is not the measured native adapter output")
        start, stop, first, last = plan
        original = logits.argmax(dim=1)
        stride = MEL_ROWS_PER_TALKER_FRAME
        if original.shape != (1, 4 * (stop - start)) or residual.shape != (1, stride * (stop - start), 80):
            raise ValueError("original E2 adapter window shape changed")
        chosen = replace_window_codes(original, start, self.labels) if self.substitute else original
        gain = self.gain
        if self.time_gain is not None:
            # Adapter calls overlap. Apply the same absolute pre-drop gain to
            # each repeated row, including rows covered by decoder lookahead.
            gain = self.time_gain[stride * start:stride * stop]
            if gain.numel() != residual.shape[1]:
                raise ValueError("native adapter window exceeds the registered temporal gain")
            gain = gain.to(residual.dtype)[None, :, None]
        if self.substitute or not self.include_residual or gain is not None:
            code_condition = self.adapter.pla(self.adapter.emb(chosen)).repeat_interleave(2, dim=1)
            if self.include_residual:
                code_condition = code_condition + (residual if gain is None else residual * gain)
            conditioning = code_condition.transpose(1, 2)
            if self.time_gain is not None and not self.substitute:
                conditioning = torch.where(gain.transpose(1, 2) == 1, released, conditioning)
        emitted = slice(4 * (first - start), 4 * (last - start))
        mask = self.engine.keep65(4 * first, 4 * (last - first))
        self.original.append(original[0, emitted][mask[::2]])
        self.served.append(chosen[0, emitted][mask[::2]])
        mel = slice(stride * (first - start), stride * (last - start))
        self.residual_power.append(residual[0, mel][mask].square())
        return conditioning

    def finish(self):
        if self.labels is None or self.pending is not None or not self.served:
            raise RuntimeError("native codec trace ended before every window was rendered")
        original, served = (torch.cat(values) for values in (self.original, self.served))
        if len(original) < len(self.labels):
            raise RuntimeError("native cadence emitted fewer rows than the human target")
        power = float(torch.cat(self.residual_power).mean().sqrt())
        self.labels = None
        return original, served, power


def render_cases(args, engine, core, cases, fitted, baseline, capture):
    codec = NativeCodecTrace(engine, core)
    rows = []
    for index, (case, native) in enumerate(zip(cases, baseline["rows"], strict=True)):
        key = case["id"]
        target = fitted[key]["arms"]["first-word-weighted"]
        if key != native["id"]:
            raise ValueError("archive and selected words differ")
        frames_path = args.previous / "fit" / target["file"]
        human_path = args.codec / case["codec_file"]
        if digest(frames_path) != target["sha256"] or digest(human_path) != case["codec_file_sha256"]:
            raise ValueError(f"native fitted frames or reference codes drifted for {key}")
        frames = load_file(frames_path, device="cuda")["frames"]
        labels = load_file(human_path, device="cuda")["speech_token"].flatten().long()
        baseline_audio = native["arms"]["first-word-weighted"]
        if (digest(args.previous / "render" / baseline_audio["file"]) != baseline_audio["sha256"]
                or frames.shape[0] != target["frames"] or len(labels) != target["codes"]):
            raise ValueError("fitted input and prior waveform receipt disagree")
        with torch.no_grad():
            expected = emit(core.m2, frames, len(labels))[0].argmax(dim=1)
        first = case["first_word_code_indices"]
        checks = {}
        traces = {"reference_codes": labels.cpu(), "optimizer_codes": expected.cpu()}
        original_codes = None
        for name in ARMS:
            codec.begin(labels, name)
            pcm, plans, decoder = render(engine, core, {"id": key, "language": "en"}, frames, index, args.seed + index)
            raw, served, residual = codec.finish()
            if original_codes is None:
                original_codes = raw
            if not torch.equal(original_codes, raw):
                raise ValueError(f"an acoustic ablation changed the measured fitted hard codes for {key}")
            if plans != baseline_audio["adapter_plans"] or decoder != baseline_audio["decoder_batches"]:
                raise ValueError(f"conditioning arms changed the native acoustic schedule for {key}")
            path = args.out / f"{key}-{name}.wav"
            _wav(path, pcm)
            checks[name] = {"file": path.name, "sha256": digest(path), "samples": len(pcm) // 2,
                            "codes": len(labels), "hard_codes_exact": int((served[:len(labels)] == labels).sum()),
                            "first_word_codes": len(first),
                            "first_word_codes_exact": int((served[first] == labels[first]).sum()),
                            "fitted_residual_rms": residual}
            if name == "fitted-full":
                checks[name]["archived_pcm_exact"] = checks[name]["sha256"] == baseline_audio["sha256"]
                checks[name]["optimizer_top1_exact"] = int((raw[:len(labels)] == expected).sum())
                checks[name]["first_word_optimizer_top1_exact"] = int((raw[first] == expected[first]).sum())
                checks[name]["optimizer_record_matches_new_measurement"] = (
                    int((expected == labels).sum()) == target["code_exact"]
                    and int((expected[first] == labels[first]).sum()) == target["first_word_code_exact"])
            traces[f"{name}_codes"] = served.cpu()
        traces["fitted_native_codes"] = original_codes.cpu()
        tensors = args.out / f"{key}-codec-trace.safetensors"
        save_file(traces, tensors)
        rows.append({"id": key, "split": case["split"], "role": case["role"], "reference": native["reference"],
                     "speaker": case["speaker"], "pair_id": case["pair_id"], "arms": checks,
                     "baseline_stock": native["arms"]["stock"], "capture_sha256": capture[key]["latent_sha256"],
                     "trace": tensors.name, "trace_sha256": digest(tensors)})
        print(key, {name: result["first_word_codes_exact"] for name, result in checks.items()}, flush=True)
    codec.hook.remove()
    return rows


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("replay requires its exact negotiated CUDA device")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024 ** 2 <= capacity:
        raise ValueError("invalid native renderer memory cap")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024 ** 2 / capacity)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native renderer source differs from the pinned audit")
    verify_capture_model(args.model, audit, None)
    previous = args.previous
    selected = read_pinned(previous / "registration" / "selection.json", args.selection_sha256)
    fitted = read_pinned(previous / "fit" / "summary.json", args.fit_sha256)
    baseline = read_pinned(previous / "render" / "manifest.json", args.render_sha256)
    capture = read_pinned(previous / "capture" / "summary.json", fitted["native_summary_sha256"])
    if (fitted["selection_sha256"] != args.selection_sha256 or fitted["audit_sha256"] != args.audit_sha256
            or baseline["fit_summary_sha256"] != args.fit_sha256):
        raise ValueError("registered native code comparison has incompatible lineage")
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(args.seed)
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    (args.out / "ready").touch()
    try:
        rows = render_cases(args, engine, core, selected["cases"], {item["id"]: item for item in fitted["rows"]},
                            baseline, {item["id"]: item for item in capture["rows"]})
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {
        "scope": "Original E2 scheduler with exact per-window hard codes and a controlled continuous residual.",
        "selection_sha256": args.selection_sha256, "fit_sha256": args.fit_sha256, "render_sha256": args.render_sha256,
        "voice_sha256": audit["conditioning"]["sha256"], "seed": args.seed, "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "audit", "model", "upstream", "codec", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection", "fit", "render", "audit"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    run(parser.parse_args())
