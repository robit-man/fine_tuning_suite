"""Compare visual order with identical frames, typed selectors, and Omni residual ablation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event

from PIL import Image, ImageDraw


SIZE = 384
FPS = 2
PALETTE = {
    "red": (219, 32, 43), "green": (37, 172, 66), "blue": (27, 89, 218),
    "yellow": (239, 212, 27), "purple": (149, 53, 197), "orange": (244, 121, 31),
}
CLIPS = (
    ("ellipse", ("blue", "yellow", "red"), "purple"),
    ("square", ("orange", "purple", "green"), "yellow"),
    ("diamond", ("green", "red", "purple"), "orange"),
    ("ellipse", ("yellow", "blue", "orange"), "green"),
)
SELECTORS = {
    "first": "What color is the large center shape at the start of the video? Reply with only one color word.",
    "last": "What color is the large center shape at the end of the video? Reply with only one color word.",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def prepare(out):
    out.mkdir(mode=0o700)
    files, cases = {}, []
    for i, (shape, colors, distractor) in enumerate(CLIPS):
        names = []
        for n, color in enumerate(color for color in colors for _ in range(2)):
            image = Image.new("RGB", (SIZE, SIZE), (186, 186, 183))
            draw = ImageDraw.Draw(image)
            draw.ellipse((303, 28, 356, 81), fill=PALETTE[distractor])
            x, y = 190 + (n - 2) * 3, 193 + (i % 2) * 10
            corners = (x - 85, y - 85, x + 85, y + 85)
            if shape == "ellipse":
                draw.ellipse(corners, fill=PALETTE[color])
            elif shape == "square":
                draw.rectangle(corners, fill=PALETTE[color])
            else:
                draw.polygon([(x, y - 107), (x + 107, y), (x, y + 107), (x - 107, y)], fill=PALETTE[color])
            name = f"clip-{i}-{n}.png"
            image.save(out / name)
            names.append(name)
            files[name] = digest(out / name)
        for order, frames, temporal in (("forward", names, colors), ("reverse", names[::-1], colors[::-1])):
            for selector, expected in (("first", temporal[0]), ("last", temporal[-1])):
                cases.append({"id": f"{i}-{order}-{selector}", "clip": i, "order": order,
                              "selector": selector, "prompt": SELECTORS[selector], "answer": expected,
                              "frames": frames})
    write(out / "manifest.json", {"scope": "new three-color events with a static corner-color distractor",
                                 "fps": FPS, "files": files, "cases": cases})


def measure(args):
    import torch

    from training_suite.models.qwen4_video_backplane import LayerwiseVideoRows
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("temporal order requires the broker-scoped GPU")
    path = args.fixtures / "manifest.json"
    if digest(path) != args.fixtures_sha256:
        raise ValueError("temporal order fixture manifest changed")
    manifest = json.loads(path.read_text())
    frames = {}
    for name, expected in manifest["files"].items():
        if Path(name).name != name or digest(args.fixtures / name) != expected:
            raise ValueError("temporal order frame changed")
        with Image.open(args.fixtures / name) as image:
            frames[name] = image.convert("RGB")
    profile = read_profile(args.profile)
    if profile.get("prism_video", {}).get("source") != "qwen4_with_omni_residuals":
        raise ValueError("temporal order requires a combined native visual profile")
    args.out.mkdir(mode=0o700)
    backplane, _, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    receipt = {"fixture_sha256": args.fixtures_sha256, "profile_sha256": digest(args.profile),
               "gpu": args.gpu, "runtime": metadata, "max_new_tokens": 24}
    write(args.out / "ready.json", receipt)
    native_encoder = backplane.encode_video

    def withhold(images):
        rows, grid = native_encoder(images)
        if not isinstance(rows, LayerwiseVideoRows):
            raise ValueError("combined visual path failed to return the Omni residuals")
        return rows.embeddings, grid

    results = {}
    for lane, encode in (("combined", native_encoder), ("withheld", withhold)):
        backplane.encode_video = encode
        rows = []
        for case in manifest["cases"]:
            video = {"type": "video", "fps": manifest["fps"], "frames": [frames[name] for name in case["frames"]]}
            messages = [{"role": "user", "content": [video, {"type": "text", "text": case["prompt"]}]}]
            with torch.inference_mode():
                packed = backplane.pack(messages)
            tokens, complete = backplane.generate_token_ids(packed, max_new_tokens=receipt["max_new_tokens"],
                                                             cancelled=Event())
            parsed, error = {}, None
            if complete:
                try:
                    parsed = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
                except ValueError as exc:
                    error = str(exc)
            reply = (parsed.get("content") or "").strip()
            passed = bool(parsed) and not parsed["tool_calls"] and reply.casefold() == case["answer"]
            row = {"id": case["id"], "clip": case["clip"], "order": case["order"], "selector": case["selector"],
                   "expected": case["answer"], "reply": reply, "complete": complete, "error": error, "passed": passed}
            rows.append(row)
            print(json.dumps({"lane": lane, **row}), flush=True)
        groups = {row["clip"] for row in rows}
        results[lane] = {"rows": rows, "exact_answers": sum(row["passed"] for row in rows), "cases": len(rows),
                         "complete_counterfactual_groups": sum(all(row["passed"] for row in rows if row["clip"] == group)
                                                                for group in groups), "groups": len(groups)}
    write(args.out / "summary.json", {**receipt, "lanes": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    for name in ("profile", "fixtures", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--fixtures-sha256", required=True)
    run.add_argument("--gpu", required=True)
    run.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
    else:
        measure(args)


if __name__ == "__main__":
    main()
