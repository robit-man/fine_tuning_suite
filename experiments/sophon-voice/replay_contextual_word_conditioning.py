"""Replay stock and fitted word conditioning through the original E2 scheduler."""

from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_contextual_stock_clock import ARM, load_experiment
from fit_shared_talker import verify_capture_model
from replay_saved_talker_frames import prime_renderer
from score_contextual_shared_eval import pinned
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


CONTROLS = ("word-conditioning", "word-codes")


def window_code_indices(positions, start, stop):
    indices = torch.arange(4 * start, 4 * stop, device=positions.device)
    compact = indices - indices // 26
    selected = (indices % 26 != 25) & torch.isin(compact, positions)
    return compact, selected


def window_focus(positions, start, stop):
    """Locate the retained word-code slots in an overlapping native adapter window."""
    return window_code_indices(positions, start, stop)[1]


def interior_word_codes(positions, edge_codes):
    """Protect the same number of original code slots at both word boundaries."""
    if edge_codes < 0 or len(positions) <= 2 * edge_codes:
        raise ValueError("The registered word has no editable interior at this edge protection")
    return positions[edge_codes:len(positions) - edge_codes]


class WordConditioningReplay:
    """Preserve the stock decoder input outside the original recognized word clock."""

    def __init__(self, engine, core):
        self.adapter = core.m2
        if self.adapter.soft_g != 0 or core.adg is not None:
            raise ValueError("Word controls require the original eager hard-code adapter")
        self.windows = []
        self.pending = None
        self.mode = None
        self.hook = self.adapter.register_forward_hook(self.capture)
        trace = self

        class RenderWithWordControl(engine.Render):
            def ad_apply(self, conditioning, plan):
                return super().ad_apply(trace.condition(conditioning, plan), plan)

        engine.Render = RenderWithWordControl

    def begin(self, mode, positions, *, collect=False, code_values=None):
        if self.pending is not None or self.mode is not None:
            raise RuntimeError("The previous native adapter trace is still open")
        if collect and mode not in ("stock", "word-codes"):
            raise ValueError("Training capture requires stock detail and verified hard codes")
        if code_values is not None and (mode != "word-codes" or code_values.shape != positions.shape
                                        or code_values.dtype != torch.long):
            raise ValueError("Direct code replay needs one verified hard code per selected position")
        if mode == "stock":
            self.windows.clear()
        self.mode, self.positions = mode, positions
        self.code_values = code_values
        self.collect = collect
        self.emitted_codes, self.emitted_conditioning = [], []
        self.index = 0
        self.focus_rows = 0

    def capture(self, _module, _inputs, result):
        if self.pending is not None:
            raise RuntimeError("A native adapter output was not consumed")
        self.pending = result

    def collect_window(self, plan, codes, conditioning):
        start, _, first, last = plan
        slots = torch.arange(4 * first, 4 * last, device=codes.device)
        keep = slots % 26 != 25
        low, high = 4 * (first - start), 4 * (last - start)
        self.emitted_codes.append(codes[:, low:high][:, keep].cpu())
        self.emitted_conditioning.append(conditioning[:, :, 2 * low:2 * high][:, :, keep.repeat_interleave(2)].cpu())

    def condition(self, conditioning, plan):
        if self.pending is None or self.mode is None:
            raise RuntimeError("The original renderer and adapter are out of order")
        logits, released, residual = self.pending
        self.pending = None
        start, stop, first, last = plan
        expected = (1, 80, 8 * (stop - start))
        if (conditioning.data_ptr() != released.data_ptr() or conditioning.shape != expected
                or residual.transpose(1, 2).shape != expected
                or logits.shape[::2] != (1, 4 * (stop - start))):
            raise ValueError("Native E2 conditioning does not match the audited window geometry")
        if self.mode == "stock":
            codes = logits.argmax(dim=1) if self.collect else None
            self.windows.append((tuple(plan), released.clone(), residual.clone(), codes))
            if self.collect:
                self.collect_window(plan, codes, conditioning)
            return conditioning
        stock_plan, stock, stock_residual, stock_codes = self.windows[self.index]
        self.index += 1
        if stock_plan != tuple(plan):
            raise ValueError("Fitted and stock adapter windows have different schedules")
        if self.mode == "fitted":
            return conditioning
        compact, slots = window_code_indices(self.positions, start, stop)
        mask = slots.repeat_interleave(2)
        span = slice(8 * (first - start), 8 * (last - start))
        self.focus_rows += int(mask[span].sum())
        if self.mode == "word-codes":
            codes = logits.argmax(dim=1)
            if self.code_values is not None:
                codes[:, slots] = self.code_values[torch.searchsorted(self.positions, compact[slots])]
            conditioning = (self.adapter.pla(self.adapter.emb(codes)).repeat_interleave(2, dim=1)
                            + stock_residual).transpose(1, 2)
        result = torch.where(mask[None, None, :], conditioning, stock)
        if self.collect:
            self.collect_window(plan, torch.where(slots[None, :], codes, stock_codes), result)
        return result

    def finish(self):
        mode = self.mode
        self.mode = None
        if (self.pending is not None or not self.windows
                or (mode != "stock" and self.index != len(self.windows))
                or (mode in CONTROLS and self.focus_rows != 2 * len(self.positions))):
            raise RuntimeError("The native condition trace did not cover the full registered word and schedule")
        if self.collect:
            return {"speech_token": torch.cat(self.emitted_codes, dim=1).contiguous(),
                    "mel_conditioning": torch.cat(self.emitted_conditioning, dim=2)[0].contiguous()}


def admitted_targets(args, contract):
    selection = read_pinned(args.admission, args.admission_sha256)
    replay = read_pinned(args.replay / "manifest.json", args.replay_sha256)
    planned = contract["planned_recordings"]
    rows = {row["id"]: row for row in selection["rows"]}
    waveforms = {row["id"]: row["arms"] for row in replay["rows"]}
    paired = [key for pair in selection["pairs"] if pair["admitted"] for key in pair["ids"]]
    if (not rows or len(rows) != len(selection["rows"]) or len(rows) != len(paired)
            or rows.keys() != set(paired) or any(key not in planned for key in rows)
            or selection["planned_recordings"] != planned or selection["replay_sha256"] != args.replay_sha256
            or list(waveforms) != planned
            or any(replay.get(key) != contract[key] for key in ("raw_fit_sha256", "raw_render_sha256",
                                                                "raw_comparison_sha256", "native_source_sha256"))
            or replay.get("preserve_edge_codes", 0) != 0 or "word-codes" not in replay["conditions"]):
        raise ValueError("Training targets require the registered complete pairs and original word-code replay")
    for key, row in rows.items():
        name = row["arm"]
        if (name not in ("stock", "word-codes") or row["waveform_sha256"] != waveforms[key][name]["sha256"]
                or row["samples"] != waveforms[key][name]["samples"]):
            raise ValueError(f"Admitted waveform differs from the measured replay for {key}")
    return rows


def checked_inputs(args, records):
    plan = pinned(args.run / "plan.json", args.run / "input-pins.sha256")
    fitted = pinned(args.run / "fit" / "summary.json", args.run / "results.sha256")
    waveforms = pinned(args.run / "render" / "manifest.json", args.run / "results.sha256")
    scored = pinned(args.run / "comparison.json", args.run / "comparison.sha256")
    score_path = args.run / "comparison.json"
    if (fitted.get("strength_percent") != 75 or scored["admitted"] or not scored["checks"]["improved_complete_pairs"]
            or not scored["checks"]["preserved_total_words"]
            or digest(args.run / "fit" / "summary.json") != scored["fit_sha256"]
            or scored["fit_sha256"] != waveforms["fit_summary_sha256"]
            or [case["id"] for _, case, _, _ in records] != plan["planned_recordings"]
            or [row["id"] for row in fitted["rows"]] != plan["planned_recordings"]
            or [row["id"] for row in waveforms["rows"]] != plan["planned_recordings"]
            or any(plan[field] != fitted[field] or plan[field] != waveforms[field] for field in plan)):
        raise ValueError("The control requires the registered 75 percent diagnostic with verified raw and local word scores")
    contract = {
        "scope": "Training-only paired native acoustic conditioning controls",
        "planned_recordings": plan["planned_recordings"],
        "raw_fit_sha256": scored["fit_sha256"], "raw_render_sha256": digest(args.run / "render" / "manifest.json"),
        "raw_comparison_sha256": digest(score_path), "native_source_sha256": args.native_source_sha256,
        "conditions": args.control or list(CONTROLS), "script_sha256": digest(Path(__file__)),
    }
    if args.preserve_edge_codes:
        contract["preserve_edge_codes"] = args.preserve_edge_codes
        for _, _, _, timing in records:
            interior_word_codes(timing["stock_focus_codes"], args.preserve_edge_codes)
    return plan, fitted, waveforms, contract


def compare(args, source, records, fitted, waveforms, contract, *, targets=None):
    if (not args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1):
        raise RuntimeError("Acoustic control replay requires exactly its broker-scoped CUDA device")
    capability = torch.cuda.get_device_properties(0).total_memory
    if not args.memory_mib or not 0 < args.memory_mib * 1024**2 <= capability:
        raise ValueError("The acoustic allocator must fit the leased GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capability)
    if _verified_sources(args.upstream, args.audit_data["source_revision"]) != args.audit_data["upstream_sources"]:
        raise ValueError("The original native engine differs from the pinned audit")
    verify_capture_model(args.model, args.audit_data, None)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(source["seed"])
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    trace = WordConditioningReplay(engine, core)
    (args.out / "ready").touch()
    results = []
    exported = []
    total = len(targets) if targets else len(records)
    try:
        for entry, fit_row, raw in zip(records, fitted["rows"], waveforms["rows"], strict=True):
            index, case, native, timing = entry
            key = case["id"]
            selected = targets.get(key) if targets else None
            if targets and selected is None:
                continue
            names = (("stock", "fitted", *contract["conditions"]) if selected is None else
                     ("stock",) if selected["arm"] == "stock" else ("stock", selected["arm"]))
            filename = f"{key}-{ARM}.safetensors"
            fitted_path = args.run / "fit" / filename
            target = fit_row["arms"][ARM]
            if target["file"] != filename or digest(fitted_path) != target["sha256"]:
                raise ValueError(f"Fitted frames changed for {key}")
            args.out.joinpath(key).mkdir()
            stock = load_file(args.native / f"{key}.safetensors", device="cuda")["frames"]
            edited = load_file(fitted_path, device="cuda")["frames"]
            if list(stock.shape) != native["latent_shape"] or stock.shape != edited.shape:
                raise ValueError(f"Word control changed frame shape for {key}")
            editable = interior_word_codes(timing["stock_focus_codes"], args.preserve_edge_codes)
            positions = torch.as_tensor(editable, dtype=torch.long, device="cuda")
            result = {}
            for name in names:
                frames = stock if name == "stock" else edited
                trace.begin(name, positions, collect=selected is not None)
                torch.manual_seed(source["seed"] + index)
                pcm = replay_latents(core, engine, native["language"], frames, native["native_adapter_plans"],
                                     native["native_decoder_batches"])
                emitted = trace.finish()
                path = args.out / key / f"{name}.wav"
                _wav(path, pcm)
                sha = digest(path)
                expected = raw["arms"]["stock" if name == "stock" else ARM] if name in ("stock", "fitted") else None
                if len(pcm) != 2 * native["replay_samples"] or (expected and sha != expected["sha256"]):
                    raise RuntimeError(f"Archived native replay or original sample length changed for {key}/{name}")
                result[name] = {"file": str(path.relative_to(args.out)), "sha256": sha, "samples": len(pcm) // 2}
                if selected and name == selected["arm"]:
                    count = timing["stock_codes"]
                    if (sha != selected["waveform_sha256"] or len(pcm) != 2 * selected["samples"]
                            or emitted["speech_token"].shape != (1, count)
                            or emitted["mel_conditioning"].shape != (80, 2 * count)
                            or not torch.isfinite(emitted["mel_conditioning"]).all()):
                        raise RuntimeError(f"Captured conditioning does not reproduce the admitted waveform for {key}")
                    features = args.out / key / "target.safetensors"
                    save_file(emitted, str(features))
                    exported.append({**selected, "file": str(features.relative_to(args.out)),
                                     "sha256": digest(features), "codes": count, "focus_code_indices": editable})
            results.append({"id": key, "reference": case["reference"], "arms": result})
            print(f"{len(results)}/{total} {key} exact native replay", flush=True)
    finally:
        trace.hook.remove()
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    if targets:
        if {row["id"] for row in exported} != targets.keys():
            raise RuntimeError("Target capture did not cover every admitted reading")
        write_json(args.out / "targets.json", {
            "scope": "E2 features from byte-exact replays of admitted training waveforms",
            "admission_sha256": args.admission_sha256, "reference_replay_sha256": args.replay_sha256,
            "native_source_sha256": contract["native_source_sha256"],
            "script_sha256": contract["script_sha256"], "rows": exported,
        })
    else:
        write_json(args.out / "manifest.json", {**contract, "rows": results})


def split_controls(args, contract, plan, archived):
    rendered = read_pinned(args.replay / "manifest.json", args.replay_sha256)
    if (any(rendered[key] != value for key, value in contract.items())
            or [row["id"] for row in rendered["rows"]] != plan["planned_recordings"]):
        raise ValueError("Rendered controls do not match the pinned native experiment")
    for name in contract["conditions"]:
        work = args.out / name
        render_dir = work / "render"
        render_dir.mkdir()
        results = []
        for row, expected in zip(rendered["rows"], archived["rows"], strict=True):
            key = row["id"]
            anchors = row["arms"]
            if anchors["stock"]["sha256"] != expected["arms"]["stock"]["sha256"] or anchors["fitted"]["sha256"] != expected["arms"][ARM]["sha256"]:
                raise ValueError(f"Control waveform lineage differs for {key}")
            arms = {}
            for arm, selected in (("stock", "stock"), (ARM, name)):
                item = anchors[selected]
                source = (args.replay / item["file"]).resolve(strict=True)
                if not source.is_relative_to(args.replay.resolve()) or digest(source) != item["sha256"]:
                    raise ValueError(f"Measured waveform changed for {key}/{selected}")
                dest = render_dir / f"{key}-{arm}.wav"
                os.link(source, dest)
                arms[arm] = {**item, "file": dest.name}
            results.append({"id": key, "reference": row["reference"], "arms": arms})
        write_json(render_dir / "manifest.json", {**plan, "fit_summary_sha256": digest(work / "fit" / "summary.json"),
                                                  "conditioning_control": name, "control_manifest_sha256": args.replay_sha256,
                                                  "rows": results})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "render", "split", "capture-targets"))
    for name in ("run", "registration", "clock", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "clock-sha256", "native-source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu")
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--replay-sha256")
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    parser.add_argument("--control", choices=CONTROLS, action="append")
    parser.add_argument("--preserve-edge-codes", type=int, default=0)
    args = parser.parse_args()
    if args.preserve_edge_codes < 0 or (args.control and len(set(args.control)) != len(args.control)):
        parser.error("edge protection must be nonnegative and each decoder control must be unique")
    source, records, _ = load_experiment(args)
    plan, fitted, waveforms, contract = checked_inputs(args, records)
    if args.phase == "register":
        write_json(args.out, contract)
    elif args.phase == "render":
        compare(args, source, records, fitted, waveforms, contract)
    elif args.phase == "capture-targets":
        if not all((args.admission, args.admission_sha256, args.replay, args.replay_sha256)) or args.preserve_edge_codes:
            parser.error("target capture requires the sealed training admission and its original decoder replay")
        compare(args, source, records, fitted, waveforms, contract, targets=admitted_targets(args, contract))
    else:
        if not args.replay or not args.replay_sha256:
            parser.error("splitting requires the sealed control render")
        split_controls(args, contract, plan, waveforms)


if __name__ == "__main__":
    main()
