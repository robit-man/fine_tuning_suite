"""Compare native sign reading on identical source clips at 128 and 256 pixels."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont


SIGNS = (("JASPER", "HISTORY", "MUSEUM"), ("MARIGOLD", "READING", "ROOM"),
         ("SABLE", "MEDICINE", "LIBRARY"), ("TAMARACK", "ART", "ARCHIVE"))
ORDERS = ((0, 1), (1, 0), (2, 3), (3, 2))
PROMPT = (
    "Read the two signs in the video in the order they appear. "
    "Give each complete name. If you cannot read a name, say so."
)
SYSTEM = "Answer using the current video and the user's request."


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare(out, font, font_sha256):
    if sha(font) != font_sha256:
        raise ValueError("the signage font does not match the requested pin")
    out.mkdir(mode=0o700)
    heading = ImageFont.truetype(str(font), size=34)
    lettering = ImageFont.truetype(str(font), size=33)
    files = {}
    names = []
    for number, sign in enumerate(SIGNS):
        frames = []
        for marker in range(4):
            image = Image.new("RGB", (256, 256), (226, 223, 213))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((8, 43, 247, 213), radius=11, fill=(21, 34, 45))
            for index, line in enumerate(sign):
                face = heading if index == 0 else lettering
                if draw.textlength(line, font=face) > 226:
                    raise ValueError(f"sign lettering extends past the fixture margin: {line}")
                draw.text((128, 82 + 47 * index), line, font=face, anchor="mm", fill=(250, 248, 233))
            draw.ellipse((26 + 45 * marker, 228, 36 + 45 * marker, 238), fill=(87, 106, 107))
            path = out / f"sign-{number}-{marker}.png"
            image.save(path)
            files[path.name] = sha(path)
            frames.append(path.name)
        names.append({"label": " ".join(sign).lower(), "frames": frames})
    cases = [
        {"id": f"{first}-{second}", "frames": names[first]["frames"] + names[second]["frames"],
         "expected": [names[first]["label"], names[second]["label"]]}
        for first, second in ORDERS
    ]
    write_json(out / "fixtures.json", {"font_sha256": font_sha256, "files": files, "cases": cases})


def load_fixtures(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("the probe requires the broker-selected GPU")
    manifest = args.fixtures / "fixtures.json"
    if sha(manifest) != args.fixtures_sha256:
        raise ValueError("the paired fixture manifest changed")
    fixtures = json.loads(manifest.read_text())
    frames = {}
    for name, digest in fixtures["files"].items():
        if Path(name).name != name or sha(args.fixtures / name) != digest:
            raise ValueError("a paired fixture frame changed")
        with Image.open(args.fixtures / name) as image:
            if image.size != (256, 256):
                raise ValueError("the source fixture was not rendered at 256 pixels")
            frames[name] = image.convert("RGB")
    return fixtures, frames


def measure_cases(output, receipt, fixtures, frames, decode):
    write_json(output / "ready.json", receipt)
    rows = []
    for case in fixtures["cases"]:
        started = perf_counter()
        result = {"id": case["id"], "expected": case["expected"], "answer": "", "names_exact": 0, "passed": False}
        try:
            answer = decode([frames[name] for name in case["frames"]])
        except RuntimeError as exc:
            result["error"] = str(exc)
        else:
            words = " " + " ".join(re.findall(r"\w+", answer.casefold())) + " "
            first, last = (words.find(f" {name} ") for name in case["expected"])
            result.update(answer=answer, names_exact=int(first >= 0) + int(last >= 0), passed=0 <= first < last)
        result["wall_s"] = perf_counter() - started
        write_json(output / f"{case['id']}.json", result)
        print(json.dumps(result), flush=True)
        rows.append(result)
    write_json(output / "summary.json", {**receipt, "scope": "typed native video reading only",
                                        "cases": len(rows), "passed": sum(row["passed"] for row in rows),
                                        "names_exact": sum(row["names_exact"] for row in rows), "rows": rows})


def measure(args):
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.models.qwen4_video_backplane import LayerwiseVideoRows
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile
    from training_suite.sophon_runtime import NativeTurnRuntime

    fixtures, frames = load_fixtures(args)
    profile = read_profile(args.profile)
    if "prism_video" not in profile:
        raise ValueError("the probe requires a pinned native video profile")
    if args.compare_withheld_residuals and profile["prism_video"].get("source") != "qwen4_with_omni_residuals":
        raise ValueError("withheld-residual comparison requires the combined native video profile")
    args.out.mkdir(mode=0o700)
    backplane, _embedder, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    runtime = NativeTurnRuntime(backplane)
    receipt = {"gpu": args.gpu, "profile_sha256": sha(args.profile), "runtime": metadata,
               "fixture_sha256": args.fixtures_sha256, "system": SYSTEM, "request": PROMPT, "fps": 2,
               "max_new_tokens": profile["max_new_tokens"]}

    combined = backplane.encode_video

    def withhold(frames):
        rows, grid = combined(frames)
        if not isinstance(rows, LayerwiseVideoRows):
            raise ValueError("combined encoder failed to return native rows and Omni residuals")
        return rows.embeddings, grid

    for withheld in (False, True) if args.compare_withheld_residuals else (False,):
        root = args.out
        if args.compare_withheld_residuals:
            root = root / ("withheld" if withheld else "combined")
            root.mkdir(mode=0o700)
            backplane.encode_video = withhold if withheld else combined
        for video_first in (False, True) if args.compare_orders else (args.video_first,):
            output = root
            if args.compare_orders:
                output = output / ("video-first" if video_first else "text-first")
                output.mkdir(mode=0o700)

            def decode(clip_frames):
                clip = {"type": "video", "fps": 2, "frames": clip_frames}
                parts = [{"type": "text", "text": PROMPT}, clip]
                if video_first:
                    parts.reverse()
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]
                turns = runtime.run_committed_turn(messages, speak=False, max_new_tokens=profile["max_new_tokens"])
                return " ".join(turn.text for turn in turns if isinstance(turn, NativeAssistantTurn))

            measure_cases(output, {**receipt, "video_first": video_first, "omni_residuals_withheld": withheld},
                          fixtures, frames, decode)


def measure_teacher(args):
    import numpy as np

    from training_suite.evals.qwen_omni_mmau import MODEL_REVISION, NativeWorker, check_layout, check_toolchain

    fixtures, frames = load_fixtures(args)
    snapshot = args.snapshot.resolve(strict=True)
    if snapshot.name != MODEL_REVISION:
        raise ValueError("the Omni teacher must use the pinned snapshot")
    toolchain = check_toolchain()
    layout = check_layout(snapshot, args.source_manifest, args.acquisition)
    worker = NativeWorker(snapshot, args.cuda_memory_limit_mib, args.gpu)
    processor = worker.processor.processor
    prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "text", "text": PROMPT}, {"type": "video"},
    ]}]
    template = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    args.out.mkdir(mode=0o700)
    sizes = (None,) if args.adaptive_only else (128, 256)
    lanes = [(size, False) for size in sizes]
    if args.deepstack_ablation:
        lanes.append((None, True))

    for size, ablate in lanes:
        name = "adaptive-without-deepstack" if ablate else ("adaptive" if size is None else str(size))
        output = args.out / name
        output.mkdir(mode=0o700)
        observed_grids = []
        interventions = []
        receipt = {"gpu": args.gpu, "fixture_sha256": args.fixtures_sha256, "system": SYSTEM, "request": PROMPT,
                   "fps": 2, "max_new_tokens": 96, "runtime": {"video_encoder_source": "qwen3_omni_original",
                                                              "video_frame_size": size, "video_grids": observed_grids,
                                                              "deepstack_enabled": not ablate},
                   "layout": layout, "toolchain": toolchain}

        def withhold_deepstack(_module, positional, kwargs):
            if kwargs.get("deepstack_visual_embeds") is not None:
                interventions.append(len(kwargs["deepstack_visual_embeds"]))
                return positional, {**kwargs, "deepstack_visual_embeds": None}
            return None

        def decode(clip_frames):
            video = np.stack([np.asarray(frame if size is None else frame.resize((size, size)))
                              for frame in clip_frames])
            resize = {} if size is None else {"do_resize": False}
            with worker.torch.inference_mode():
                inputs = processor(text=template, videos=[video], do_sample_frames=False, fps=2.0,
                                   return_tensors="pt", use_audio_in_video=False, **resize)
                temporal, height, width = inputs["video_grid_thw"][0].tolist()
                if (temporal != len(clip_frames) // 2
                        or (size is not None and (height, width) != (size // 16, size // 16))):
                    raise ValueError("the teacher preprocessing changed the requested video geometry")
                observed_grids.append([temporal, height, width])
                inputs = inputs.to(worker.model.device).to(worker.model.dtype)
                reply, audio = worker.model.generate(**inputs, return_audio=False, thinker_max_new_tokens=96,
                                                     thinker_do_sample=False, thinker_return_dict_in_generate=True,
                                                     use_audio_in_video=False)
                if audio is not None:
                    raise RuntimeError("the native visual teacher unexpectedly returned audio")
                end = worker.model.thinker.generation_config.eos_token_id
                stop_ids = {end} if isinstance(end, int) else set(end or [])
                generated = reply.sequences[:, inputs["input_ids"].shape[1]:]
                if generated.size(1) == 96 and generated[0, -1].item() not in stop_ids:
                    raise RuntimeError("native visual teacher exhausted the response budget")
                return worker.processor.decode(generated)

        hook = (worker.model.thinker.model.register_forward_pre_hook(withhold_deepstack, with_kwargs=True)
                if ablate else nullcontext())
        with hook:
            measure_cases(output, receipt, fixtures, frames, decode)
        if ablate:
            if len(interventions) != len(fixtures["cases"]):
                raise RuntimeError("DeepStack ablation did not intercept every native visual prefill")
            write_json(output / "ablated-prefills.json", {"tap_counts": interventions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--out", required=True, type=Path)
    create.add_argument("--font", required=True, type=Path)
    create.add_argument("--font-sha256", required=True)
    run = commands.add_parser("run")
    run.add_argument("--profile", required=True, type=Path)
    order = run.add_mutually_exclusive_group()
    order.add_argument("--video-first", action="store_true",
                       help="Match video-first training prefixes for the typed diagnostic")
    order.add_argument("--compare-orders", action="store_true",
                       help="Run text-first and video-first prefixes against the same loaded backplane")
    run.add_argument("--compare-withheld-residuals", action="store_true",
                     help="Repeat the same clips with the combined profile's Omni residuals withheld")
    teacher = commands.add_parser("teacher")
    teacher.add_argument("--snapshot", required=True, type=Path)
    teacher.add_argument("--source-manifest", required=True, type=Path)
    teacher.add_argument("--acquisition", required=True, type=Path)
    teacher.add_argument("--adaptive-only", action="store_true",
                         help="Use the untouched Omni processor's native spatial resizing")
    teacher.add_argument("--deepstack-ablation", action="store_true",
                         help="Also compare the same adaptive runs with multimodal DeepStack residuals withheld")
    for probe in (run, teacher):
        probe.add_argument("--fixtures", required=True, type=Path)
        probe.add_argument("--fixtures-sha256", required=True)
        probe.add_argument("--out", required=True, type=Path)
        probe.add_argument("--gpu", required=True)
        probe.add_argument("--cuda-memory-limit-mib", required=True, type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out, args.font, args.font_sha256)
    elif args.command == "teacher":
        if args.deepstack_ablation and not args.adaptive_only:
            parser.error("--deepstack-ablation requires --adaptive-only")
        measure_teacher(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
