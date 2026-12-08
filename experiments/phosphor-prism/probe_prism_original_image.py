"""Compare native Qwen4 image inference and replay matched Prism image turns."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
from threading import Event

from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def pinned_file(folder, row, field):
    name = row[field]
    if Path(name).name != name:
        raise ValueError("fixture assets must be local to their manifest")
    path = folder / name
    if sha(path) != row[f"{field}_sha256"]:
        raise ValueError(f"image benchmark asset changed: {name}")
    return path


def cases(args):
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError("image fixture manifest changed")
    rows = json.loads(args.manifest.read_text())["cases"]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("image fixture cases need distinct names")
    for row in rows:
        if Path(row["id"]).name != row["id"]:
            raise ValueError("invalid image case name")
        pinned_file(args.manifest.parent, row, "image")
    return rows


def select_cases(args):
    rows = cases(args)
    if args.split is not None:
        rows = [row for row in rows if row.get("split") == args.split]
        if not rows:
            raise ValueError(f"no image replay cases for {args.split}")
    return rows


def native_decode(backplane, messages, values, processor, limit):
    import torch

    native = backplane.geometry
    raw = backplane.encoder.render_tokens(messages, add_generation_prompt=True, **backplane.thinking_controls())
    marker = native.config.image_token_id
    pos = raw.index(marker)
    grid = values["image_grid_thw"].to("cuda:0")
    slots = int(grid.prod()) // processor.merge_size**2
    ids = torch.tensor([raw[:pos] + [marker] * slots + raw[pos + 1:]], device="cuda:0")
    native.rope_deltas = None
    output = native(input_ids=ids, pixel_values=values["pixel_values"].to("cuda:0"), image_grid_thw=grid,
                    mm_token_type_ids=(ids == marker).int(), use_cache=True, return_dict=True)
    rope_delta = native.rope_deltas.detach().clone()
    tokens, trace = [], []
    stopped = False
    end = backplane.model.generation_config.eos_token_id
    stop_ids = {end} if isinstance(end, int) else set(end)
    for step in range(limit):
        logits = backplane.model.lm_head(output.last_hidden_state[:, -1:])
        trace.append(logits.detach().cpu())
        next_token = logits[:, -1].argmax(-1, keepdim=True)
        token = next_token.item()
        if token in stop_ids:
            stopped = True
            break
        tokens.append(token)
        if step + 1 < limit:
            output = native(input_ids=next_token, cache=output.cache, use_cache=True, return_dict=True)
    return ids, rope_delta, tokens, stopped, trace


def parity(args):
    import torch
    from transformers import Qwen2VLImageProcessor

    from training_suite.sophon_native_server import load_acoustic_stack, read_profile

    rows = cases(args)
    profile = read_profile(args.profile)
    backplane, _, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    processor = Qwen2VLImageProcessor.from_pretrained(profile["prism_video"]["processor"], local_files_only=True)
    args.out.mkdir(mode=0o700)
    result = {"scope": "original conditional Qwen4 image forward versus the deployed Prism text trunk, same weights and CUDA placement",
              "manifest_sha256": args.manifest_sha256, "profile_sha256": sha(args.profile), "runtime": metadata, "cases": []}
    write_json(args.out / "ready.json", metadata)
    limit = profile["max_new_tokens"]
    with torch.inference_mode():
        for row in rows:
            with Image.open(args.manifest.parent / row["image"]) as still:
                image = still.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                      {"type": "text", "text": row["question"]}]}]
            values = processor(images=[image], return_tensors="pt")
            packed = backplane.pack(messages)
            ids, delta, tokens, stopped, expected = native_decode(backplane, messages, values, processor, limit)
            actual = []

            def capture_logits(_model, _inputs, output):
                actual.append(output.logits.detach().cpu())

            with backplane.model.register_forward_hook(capture_logits):
                prism_tokens, prism_stopped = backplane.generate_token_ids(packed, max_new_tokens=limit, cancelled=Event())
            exact_trace = len(actual) == len(expected) and all(torch.equal(a, b) for a, b in zip(actual, expected))
            decoded = backplane.parse_assistant_ids(prism_tokens, backplane.tokenizer)
            record = {"id": row["id"], "grid": values["image_grid_thw"].tolist(), "prefix_exact": torch.equal(ids, packed.input_ids),
                      "rope_delta_exact": torch.equal(delta, packed.rope_delta), "prefill_logits_exact": torch.equal(actual[0], expected[0]),
                      "decode_logits_exact": exact_trace, "greedy_ids_exact": prism_tokens == tokens, "decode_steps": len(actual) - 1,
                      "completed_in_both": stopped and prism_stopped, "native_reply": decoded["content"],
                      "decoded_tokens": len(prism_tokens)}
            result["cases"].append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    result["parity_cases"] = sum(all(row[key] for key in ("prefix_exact", "rope_delta_exact", "prefill_logits_exact",
                                                          "decode_logits_exact", "greedy_ids_exact", "completed_in_both"))
                                 for row in result["cases"])
    write_json(args.out / "summary.json", result)


async def replay_images(args):
    from native_tool_holdout import normalized, score
    from probe_native_acoustic_websocket import read_pcm_fixture
    from replay_prism_video_turn import replay_when_ready, write_wav
    from training_suite.sophon_speech import SAMPLE_RATE

    rows = select_cases(args)
    args.out.mkdir(mode=0o700)
    evidence = []
    for row in rows:
        audio = pinned_file(args.manifest.parent, row, "audio")
        encoded = base64.b64encode((args.manifest.parent / row["image"]).read_bytes()).decode()
        capture, speech = await replay_when_ready(args.url, read_pcm_fixture(audio),
                                                  image={"mime_type": "image/png", "base64": encoded})
        capture.pop("passed", None)
        expected = {"calls": row.get("calls", []), "final_phrase_groups": row.get("final_phrase_groups", [row["expected"]])}
        scored = score(expected, capture)
        reply = scored["final_text"] or ""
        words = f" {normalized(reply)} "
        excluded = any(f" {normalized(phrase)} " in words for phrase in row["other"])
        case = {"id": row["id"], "pair": row["pair"], "reply": reply, "checks": scored["checks"],
                "unexpected_label": excluded, "passed": scored["passed"] and not excluded}
        wave_file = args.out / f"{row['id']}.wav"
        if speech:
            write_wav(wave_file, speech, SAMPLE_RATE)
            case["reply_sha256"] = sha(wave_file)
        write_json(args.out / f"{row['id']}.json", {"case": row, "capture": capture, "outcome": case})
        evidence.append(case)
        print(json.dumps(case, ensure_ascii=False), flush=True)
    pair_counts = Counter(item["pair"] for item in evidence)
    pair_passes = Counter(item["pair"] for item in evidence if item["passed"])
    write_json(args.out / "summary.json", {"scope": "native acoustic WebSocket with matched recorded speech and current images",
                                           "cases": len(evidence), "passed": sum(item["passed"] for item in evidence),
                                           "pairs_passed": sum(count == pair_passes[key] for key, count in pair_counts.items() if count > 1),
                                           "manifest_sha256": args.manifest_sha256, "results": evidence})


def compare_replays(args):
    rows = select_cases(args)
    expected = {row["id"]: row for row in rows}
    lanes = {"frozen": args.frozen, "adapted": args.adapted}
    captures = {}
    summaries = {}
    for name, directory in lanes.items():
        report = json.loads((directory / "summary.json").read_text())
        cases_by_id = {row["id"]: row for row in report["results"]}
        if (report["manifest_sha256"] != args.manifest_sha256 or report["cases"] != len(expected)
                or len(report["results"]) != len(expected) or cases_by_id.keys() != expected.keys()):
            raise ValueError(f"{name} replay differs from the frozen image cohort")
        captures[name] = cases_by_id
        summaries[name] = {"passed": report["passed"], "summary_sha256": sha(directory / "summary.json")}
    outcomes = []
    for case in rows:
        key = case["id"]
        records = {name: json.loads((directory / f"{key}.json").read_text()) for name, directory in lanes.items()}
        if any(item["case"] != case or item["outcome"] != captures[name][key] for name, item in records.items()):
            raise ValueError(f"case or outcome differs from the manifest or summary: {key}")
        hashes = {item["capture"]["fixture_pcm_sha256"] for item in records.values()}
        if len(hashes) != 1:
            raise ValueError(f"{key} used different committed PCM across lanes")
        results = {}
        for name, item in records.items():
            calls = [event["name"] for event in item["capture"]["events"] if event["type"] == "response.tool.call"]
            results[name] = {"passed": item["outcome"]["passed"], "calls": calls, "reply": item["outcome"]["reply"],
                             "failed_checks": [label for label, ok in item["outcome"]["checks"].items() if not ok]}
        outcomes.append({"id": key, "kind": case.get("kind", case["pair"]), **results})
    for name, summary in summaries.items():
        if summary["passed"] != sum(row[name]["passed"] for row in outcomes):
            raise ValueError(f"{name} summary pass count disagrees with individual receipts")
    write_json(args.out, {"scope": "paired native spoken-image replay on identical images and recorded PCM",
                          "manifest_sha256": args.manifest_sha256, "cases": len(rows), **summaries,
                          "gains": [row["id"] for row in outcomes if row["adapted"]["passed"] and not row["frozen"]["passed"]],
                          "losses": [row["id"] for row in outcomes if row["frozen"]["passed"] and not row["adapted"]["passed"]],
                          "results": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    reference = modes.add_parser("parity")
    reference.add_argument("--profile", type=Path, required=True)
    reference.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    replay = modes.add_parser("replay")
    replay.add_argument("--url", required=True)
    compare = modes.add_parser("compare")
    compare.add_argument("--frozen", type=Path, required=True)
    compare.add_argument("--adapted", type=Path, required=True)
    for mode in (replay, compare):
        mode.add_argument("--split", choices=("train", "validation", "holdout"))
    for mode in (reference, replay, compare):
        mode.add_argument("--manifest", type=Path, required=True)
        mode.add_argument("--manifest-sha256", required=True)
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "parity":
        parity(args)
    elif args.mode == "replay":
        asyncio.run(replay_images(args))
    else:
        compare_replays(args)


if __name__ == "__main__":
    main()
