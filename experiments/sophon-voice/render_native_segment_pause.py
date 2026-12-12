"""Render an audited timing comparison at the original Talker segment junction."""

from argparse import ArgumentParser
import datetime
from pathlib import Path
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_segment_pause import STOCK_GAP_S, context_offset
from prepare_native_segment_pause import boundary_positions, stock_router


RATE = 24000
ARMS = {"stock": 0., "zero": 0., "half": .5, "unit": 1., "strong": 1.5}
VOICE = "dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1"


def reserve(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    inputs = read_pinned(args.manifest, args.manifest_sha256)
    if (fit["manifest_sha256"] != args.manifest_sha256
            or not (fit["passed_target_gate"] or fit.get("evaluation_only"))
            or fit["selected_on_training_folds"] != "context" or digest(args.server) != inputs["server_sha256"]):
        raise ValueError("Expected a qualifying contextual fit on the same native router")
    split = stock_router(args.server)
    texts = {row["parent"]: row["annotation"] for row in inputs["review"]}
    segments, examples, scripts = [], [], {}
    weights = fit["parameters"]
    for row in fit["rows"]:
        if row["split"] != "dev":
            continue
        text = texts[row["neutral"]]
        script_key = (row["script_sha256"], text)
        if script_key not in scripts:
            parts = split(text)
            ids = [f"segment-{len(scripts)+1:02d}-{index+1:02d}" for index in range(len(parts))]
            segments.extend([key, "en", part] for key, part in zip(ids, parts, strict=True))
            scripts[script_key] = (parts, ids)
        parts, ids = scripts[script_key]
        if "".join(parts) != text or row["boundary"] not in boundary_positions(parts):
            raise ValueError("One registered developmental boundary no longer matches the pinned Talker")
        calculated = context_offset(row["features"], weights)
        if not np.isclose(calculated, row["speaker_script_disjoint"]["context"], rtol=0, atol=1e-12):
            raise ValueError("Frozen model does not reproduce a registered duration adjustment")
        examples.append({"id": f"comparison-{len(examples)+1:02d}", "style": row["style"],
                         "boundary": row["boundary"]["number"], "script_sha256": row["script_sha256"],
                         "segments": ids, "text": text, "offset_s": calculated,
                         **({"evaluation_corpus": row["evaluation_corpus"], "reader": row["speaker"]}
                            if fit.get("evaluation_only") else {})})
    if len(examples) != fit["dev_rows"] or len({key for key, _ in scripts}) != fit["dev_scripts"]:
        raise ValueError("Listening panel must include the entire measured cohort")
    args.out.mkdir(mode=0o700)
    panel = args.out / "panel.json"
    write_json(panel, segments)
    write_json(args.out / "plan.json", {"scope": "Original posed text segments with learned seam timing",
                                       "fit_sha256": args.fit_sha256, "panel_sha256": digest(panel),
                                       "router_sha256": inputs["server_sha256"], "arms": ARMS,
                                       **({"frozen_fit_sha256": fit["frozen_fit_sha256"]} if fit.get("evaluation_only") else {}),
                                       "stock_gap_s": STOCK_GAP_S, "examples": examples})


def pcm_bytes(path):
    with wave.open(str(path), "rb") as file:
        if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, RATE):
            raise ValueError(f"Unexpected native audio format for {path}")
        return file.readframes(file.getnframes())


def save_pcm(path, data):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(data)


def joined_pcm(parts, gaps):
    frames = [parts[0]]
    for gap, part in zip(gaps, parts[1:], strict=True):
        frames.extend((bytes(2 * gap), part))
    return b"".join(frames)


def verify_join(decoded, parts, gaps):
    cursor = 0
    for index, part in enumerate(parts):
        if decoded[cursor:cursor + len(part)] != part:
            raise ValueError("A voiced source segment changed")
        cursor += len(part)
        if index < len(gaps):
            length = gaps[index] * 2
            if decoded[cursor:cursor + length] != bytes(length):
                raise ValueError("A seam has a changed PCM level or length")
            cursor += length
    if cursor != len(decoded):
        raise ValueError("Unexpected samples after the final segment")


def render(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    source = read_pinned(args.capture.with_name("source.json"), args.source_sha256)
    if (source["panel_sha256"] != plan["panel_sha256"] or source["voice_sha256"] != VOICE
            or source["arm"] != "stock" or source["overlay_sha256"] is not None or plan["arms"] != ARMS):
        raise ValueError("Capture differs from the frozen native listening plan")
    rows = {row["id"]: row for row in capture["rows"]}
    needed = {key for row in plan["examples"] for key in row["segments"]}
    if rows.keys() != needed or capture["completed"] != len(needed) or capture["replay_exact"] != len(needed):
        raise ValueError("Incomplete original Talker waveform inventory")
    signals = {}
    for key, row in rows.items():
        path = args.capture.parent / f"{key}.wav"
        if digest(path) != row["waveform_sha256"] or not row["native_replay_exact"]:
            raise ValueError(f"Changed segment bytes for {key}")
        signals[key] = pcm_bytes(path)
        if len(signals[key]) != 2 * row["replay_samples"]:
            raise ValueError(f"Changed segment sample count for {key}")
    args.out.mkdir(mode=0o700)
    playback, outcomes = [], []
    unchanged_segments = exact_zero = ordered_steps = strict_steps = 0
    stock_gap = round(plan["stock_gap_s"] * RATE)
    for example in plan["examples"]:
        parts = [signals[key] for key in example["segments"]]
        if not 0 <= example["boundary"] < len(parts) - 1:
            raise ValueError("Duration adjustment must target an existing segment gap")
        rendered, tracks = {}, []
        for name, strength in ARMS.items():
            requested = plan["stock_gap_s"] + strength * example["offset_s"]
            samples = max(0, round(requested * RATE))
            gaps = [stock_gap] * (len(parts) - 1)
            gaps[example["boundary"]] = samples
            path = args.out / f"{example['id']}-{name}.wav"
            save_pcm(path, joined_pcm(parts, gaps))
            verify_join(pcm_bytes(path), parts, gaps)
            unchanged_segments += len(parts)
            proof = digest(path)
            rendered[name] = {"gap_samples": samples, "sha256": proof, "requested_s": requested}
            if name != "zero":
                label = "Stock" if name == "stock" else f"{strength:g}×"
                tracks.append({"label": f"{label} · {samples / RATE * 1000:.0f} ms gap",
                               "path": path.name, "sha256": proof})
        exact_zero += rendered["zero"]["sha256"] == rendered["stock"]["sha256"]
        sizes = [rendered[name]["gap_samples"] for name in ("stock", "half", "unit", "strong")]
        direction = 1 if example["offset_s"] >= 0. else -1
        steps = [direction * (right - left) for left, right in zip(sizes[:-1], sizes[1:], strict=True)]
        ordered_steps += sum(step >= 0 for step in steps)
        strict_steps += sum(step > 0 for step in steps)
        outcomes.append({**example, "renders": rendered})
        playback.append({"id": example["id"], "reference": f"{example['style'].capitalize()} timing. {example['text']}",
                         "tracks": tracks})
    count = len(outcomes)
    cohort = "independent" if plan.get("frozen_fit_sha256") else "development"
    report = {"cases": count, "renders": count * len(ARMS), "segments_verified": unchanged_segments,
              "exact_zero": exact_zero, "ordered_steps": ordered_steps, "strict_steps": strict_steps,
              "registered_steps": count * (len(ARMS) - 2), "plan_sha256": args.plan_sha256,
              "capture_sha256": args.capture_sha256, "examples": outcomes}
    result_file = args.out / "timing.json"
    write_json(result_file, report)
    metrics = [{"group": "Sample-clock verification", "name": label, "unit": unit, "detail": detail,
                "candidate": {"value": {"source": "timing", "pointer": f"/{field}"},
                              **({"denominator": {"source": "timing", "pointer": f"/{denominator}"}} if denominator else {})},
                **({"gate": {"operator": ">=", "target": 1., "display": "All"}}
                   if field in {"exact_zero", "ordered_steps"} else {})}
               for label, detail, field, denominator, unit in (
                   ("Exact zero-strength WAVs", "Zero strength matches the stock WAV byte for byte.",
                    "exact_zero", "cases", ""),
                   ("Ordered strength steps", "Each adjacent strength pair moves the gap in the learned direction or ties.",
                    "ordered_steps", "registered_steps", ""),
                   ("Steps that change the gap", "Adjacent controls with different sample counts.",
                    "strict_steps", "registered_steps", ""),
                   ("Preserved original segment copies", "Every waveform segment was compared to the original native PCM.",
                    "segments_verified", None, "segments"),
               )]
    write_json(args.out / "report-manifest.json", {
        "schema": 1, "title": "Phosphor segment pause duration comparison", "date": datetime.date.today().isoformat(),
        "scope": "Offline replay of the pinned original Talker on confirmed native text segments.",
        "summary": "Each comparison uses the same voiced segments and varies the inserted silence at the original Talker junction.",
        "arms": {"baseline": "Stock", "candidate": "Learned timing"},
        "setup": [{"label": "Voice", "value": "Pinned original Talker baked clone"},
                  {"label": "Cohort", "value": f"{count} comparisons on {len({x['script_sha256'] for x in outcomes})} measured {cohort} scripts"},
                  {"label": "Clock", "value": "24 kHz PCM at the confirmed segment gap"}],
        "sources": {"timing": {"label": "Verified original-level render receipt", "path": "timing.json",
                               "sha256": digest(result_file)}},
        "metrics": metrics, "audio": {"selection": f"All measured {cohort} comparisons at original PCM level.",
                                      "examples": playback},
        "method": ["The model learned each pause adjustment from same-speaker human readings.",
                   "The verified original Talker router identified the text segment junctions.",
                   "The source PCM is copied byte for byte on either side of the adjustable gap."],
        "qualifications": [{"name": "Live playback", "detail": "Requires the streaming and physical conversation checks."},
                           {"name": "Listener preference", "detail": "Requires blinded independent ratings."}],
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler, inputs in (("reserve", reserve, ("fit", "manifest")), ("render", render, ("plan", "capture"))):
        command = commands.add_parser(name)
        for source in inputs:
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        if name == "reserve":
            command.add_argument("--server", type=Path, required=True)
        else:
            command.add_argument("--source-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(handler=handler)
    args = cli.parse_args()
    args.handler(args)
