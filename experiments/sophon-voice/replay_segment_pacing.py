"""Measure frozen Talker segment pacing with incremental WebSocket input."""

from argparse import ArgumentParser
import asyncio
from concurrent.futures import Future
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from threading import Event
from time import monotonic

from audit_opening_breath import digest, read_pinned, write_json
from replay_stream_stop import raw_replay
from render_native_segment_pause import RATE, save_pcm
from training_suite.sophon_segment_pacing import STOCK_GAP_S, SegmentPacing, boundary_features, context_offset, segment_boundary
from training_suite.sophon_speech import SophonSpeech


ARMS = {"stock": None, "zero": 0., "half": .5, "unit": 1., "strong": 1.5}


def reserve(args):
    held = read_pinned(args.panel, args.panel_sha256)
    fitted = read_pinned(args.fit, held["frozen_fit_sha256"])
    parts = {key: value for key, _, value in read_pinned(args.segments, held["panel_sha256"])}
    candidates = [row for row in held["examples"] if row["evaluation_corpus"] == "expresso"
                  and row["boundary"] == 0 and parts[row["segments"][0]].rstrip().endswith((".", "?", "!"))]
    Random(20261211).shuffle(candidates)
    scripts, traces, counts = set(), [], {}
    for row in candidates:
        script, style = row["script_sha256"], row["style"]
        if script in scripts or counts.get(style, 0) >= 2:
            continue
        first, *rest = [parts[key] for key in row["segments"]]
        # A following space commits the first sentence in the native splitter.
        prefix, suffix = first.rstrip() + " ", "".join(rest).lstrip()
        kind, count = segment_boundary(first)
        offset = context_offset(boundary_features(style, kind, count, 0), fitted["parameters"])
        traces.append({"id": f"stream-{len(traces)+1:02d}", "style": style, "source": row["id"],
                       "script_sha256": script, "prefix": prefix, "suffix": suffix, "offset_s": offset,
                       "kind": kind, "segment_words": count, "segments": len(row["segments"])})
        scripts.add(script)
        counts[style] = counts.get(style, 0) + 1
    if len(traces) < 6 or len(counts) < 4:
        raise ValueError("Insufficient registered sentence boundaries for the streaming panel")
    write_json(args.out, {"scope": "Pre-registered original Talker streaming transport comparison",
                          "fit_sha256": held["frozen_fit_sha256"], "held_panel_sha256": args.panel_sha256,
                          "traces": traces, "arms": ARMS})


def check_packets(frames, gaps, weights):
    pcm = b"".join(frames)
    verified = []
    for gap in gaps:
        start, size = gap["start_sample"], gap["samples"]
        end = start + size
        features = boundary_features(gap["style"], gap["kind"], gap["words"], gap["index"]) if gap["kind"] else None
        offset = context_offset(features, weights) if features and gap["style"] else 0.
        expected = max(0, round((STOCK_GAP_S + gap["strength"] * offset) * RATE))
        if size != expected or end * 2 > len(pcm) or any(pcm[start*2:end*2]):
            raise ValueError(f"Wire PCM differs from the recorded gap: {gap}")
        verified.append((start, end))
    prior = 0
    remainder = []
    for start, end in verified:
        remainder.append(pcm[prior*2:start*2])
        prior = end
    remainder.append(pcm[prior*2:])
    return pcm, sha256(b"".join(remainder)).hexdigest()


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit, plan["fit_sha256"])
    args.out.mkdir(mode=0o700)
    attempts = []
    for case_index, row in enumerate(plan["traces"]):
        arms = list(plan["arms"].items())
        Random(20261212 + case_index).shuffle(arms)
        for arm, strength in arms:
            pacing = {"style": row["style"], "strength": strength} if strength is not None else None
            try:
                frames, timing = asyncio.run(raw_replay(args.url, "en",
                    ((0., row["prefix"]), (.12, row["suffix"])), 1, False, segment_pacing=pacing))
                (stats,) = timing["worker_done"]["segs"]
                gaps = stats["segment_gaps"]
                if not gaps or timing["first_pcm"] is None:
                    raise ValueError("Worker emitted no complete spoken junction")
                pcm, voice_sha = check_packets(frames, gaps, fit["parameters"])
                first = gaps[0]
                sent = [event["seconds"] for event in timing["tx"] if event["event"] == "text"]
                file = args.out / f"{row['id']}-{arm}.wav"
                save_pcm(file, pcm)
                attempt = {"status": "done", "file": file.name, "sha256": digest(file),
                           "voiced_pcm_sha256": voice_sha, "samples": len(pcm) // 2, "receipt": timing,
                           "first_pcm_ms": (timing["first_pcm"] - sent[0]) * 1000,
                           "suffix_after_first_pcm": sent[1] > timing["first_pcm"],
                           "boundary_matches": (first["kind"], first["words"]) == (row["kind"], row["segment_words"])}
            except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                attempt = {"status": "failed", "error": str(exc)}
            attempts.append({"case": row["id"], "arm": arm, **attempt})
            print(f"progress {len(attempts)}/{len(plan['traces'])*len(plan['arms'])} {row['id']} {arm} {attempt['status']}",
                  flush=True)

    row = plan["traces"][0]
    control = {"style": row["style"], "strength": 1.}
    size = max(0, round((STOCK_GAP_S + row["offset_s"]) * RATE))
    if not size:
        raise ValueError("The stop replay requires an emitted gap packet")
    _, cancelled = asyncio.run(raw_replay(args.url, "en", ((0., row["prefix"]), (.12, row["suffix"])),
                                          1, False, segment_pacing=control, cancel_at_gap_samples=size))
    cancel_at = cancelled["cancel_sent"]
    after_cancel = [frame for frame in cancelled["rx"] if cancel_at is not None and frame["seconds"] > cancel_at]
    cancellation = {"reached_gap": cancel_at is not None,
                    "stop_to_done_ms": (cancelled["end_seconds"] - cancel_at) * 1000 if cancel_at is not None else None,
                    "received_pcm_after_cancel_samples": sum(frame["samples"] for frame in after_cancel),
                    "receipt": cancelled}
    client = SophonSpeech(args.url, timeout_s=20, segment_pacing=SegmentPacing(**control))
    reply = Future()
    pcm_out = []
    start = monotonic()
    for frame in client.continuing_frames(row["prefix"].strip(), reply, "en", cancelled=Event()):
        if frame:
            if not pcm_out:
                reply.set_result(row["prefix"] + row["suffix"])
            pcm_out.append(frame)
    cancellation["next_client_reply_samples"] = sum(map(len, pcm_out)) // 2
    cancellation["next_client_reply_ms"] = (monotonic() - start) * 1000
    complete = [item for item in attempts if item["status"] == "done"]
    paired = {(item["case"], item["arm"]): item for item in complete}
    first_samples = {key: item["receipt"]["worker_done"]["segs"][0]["segment_gaps"][0]["samples"]
                     for key, item in paired.items()}
    comparisons = []
    for case in plan["traces"]:
        identifier = case["id"]
        if all((identifier, arm) in paired for arm in ARMS):
            stock, zero, half, unit, strong = (first_samples[identifier, arm] for arm in ARMS)
            direction = 1 if case["offset_s"] > 0 else -1
            comparisons.append({"case": identifier, "equal_stock_zero_gap": stock == zero,
                                "equal_stock_zero_pcm": paired[identifier, "stock"]["sha256"] == paired[identifier, "zero"]["sha256"],
                                "ordered": all(direction * (b-a) > 0 for a, b in zip((stock, half, unit), (half, unit, strong))),
                                "stock_unit_voice_exact": paired[identifier, "stock"]["voiced_pcm_sha256"]
                                                          == paired[identifier, "unit"]["voiced_pcm_sha256"]})
    write_json(args.out / "summary.json", {
        "scope": "Incremental client-to-original Talker WebSocket and emitted PCM",
        "plan_sha256": args.plan_sha256, "attempts": attempts, "comparisons": comparisons,
        "first_pcm_ms_by_arm": {arm: median(values) for arm in ARMS
                                if (values := [item["first_pcm_ms"] for item in complete if item["arm"] == arm])},
        "cancellation": cancellation,
    })


def review(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    captured = read_pinned(args.capture, args.capture_sha256)
    held = read_pinned(args.held_panel, plan["held_panel_sha256"])
    qualified = read_pinned(args.qualification, held["fit_sha256"])
    if captured["plan_sha256"] != args.plan_sha256 or qualified["frozen_fit_sha256"] != plan["fit_sha256"]:
        raise ValueError("Streaming capture must bind the frozen plan and its human reference")
    targets = {case["id"]: human for case, human in zip(held["examples"], qualified["rows"], strict=True)}
    taken = {(item["case"], item["arm"]): item for item in captured["attempts"]}
    expected = {(row["id"], arm) for row in plan["traces"] for arm in plan["arms"]}
    if len(taken) != len(captured["attempts"]) or taken.keys() != expected:
        raise ValueError("Streaming capture must retain all registered attempts")
    recordings, pairs, omissions = [], [], []
    for row in plan["traces"]:
        target = targets[row["source"]]
        if (row["script_sha256"], row["style"], row["segment_words"]) != (
            target["script_sha256"], target["style"], target["boundary"]["right_word"]
        ):
            raise ValueError("Streaming text and human timing target differ")
        arms = {arm: f"{row['id']}-{arm}" for arm in ("stock", "unit")}
        cases = {arm: taken[row["id"], arm] for arm in arms}
        missing = [arm for arm, item in cases.items() if item["status"] != "done"]
        if missing:
            omissions.append({"case": row["id"], "failed_arms": missing})
            continue
        for arm, key in arms.items():
            item = cases[arm]
            path = (args.capture.parent / item["file"]).resolve()
            if digest(path) != item["sha256"]:
                raise ValueError(f"Streaming comparison audio changed: {path}")
            recordings.append({"parent": key, "speaker": "original-talker-clone", "review_stratum": arm,
                               "annotation": row["prefix"] + row["suffix"], "seconds": item["samples"] / RATE,
                               "playback": {"file": str(path), "sha256": item["sha256"]}})
        pairs.append({"id": row["id"], "script_sha256": row["script_sha256"], "style": row["style"],
                      "arms": arms, "right_word": row["segment_words"],
                      "insert_delta_s": row["offset_s"],
                      "targets_s": {clock: measurement["delta_s"] for clock, measurement in target["target"].items()}})
    write_json(args.out, {"scope": "Stock and unit strength on incremental native streams",
                          "audio_origin": "original Talker incremental narration", "capture_sha256": args.capture_sha256,
                          "timing_sha256": args.capture_sha256, "registered_pairs": len(plan["traces"]),
                          "review": recordings, "pairs": pairs, "omissions": omissions})


def presentation(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    captured = read_pinned(args.capture, args.capture_sha256)
    if captured["plan_sha256"] != args.plan_sha256:
        raise ValueError("Streaming report must bind its registered attempts")
    attempted = captured["attempts"]
    complete = [item for item in attempted if item["status"] == "done"]
    examples = []
    for row in plan["traces"]:
        available = {item["arm"]: item for item in complete if item["case"] == row["id"]}
        tracks = []
        for arm, strength in plan["arms"].items():
            if arm not in available:
                continue
            item = available[arm]
            gap = item["receipt"]["worker_done"]["segs"][0]["segment_gaps"][0]["samples"]
            label = "Stock" if strength is None else f"{strength:g}×"
            tracks.append({"label": f"{label} · {gap / RATE * 1000:.0f} ms first gap",
                           "path": item["file"], "sha256": item["sha256"]})
        if tracks:
            examples.append({"id": row["id"], "reference": f"{row['style'].capitalize()} pause timing. "
                             + row["prefix"] + row["suffix"], "tracks": tracks})
    count = len(plan["traces"])
    cancellation = captured["cancellation"]
    metrics = [
        {"group": "Streaming PCM", "name": "Verified complete attempts",
         "detail": "The original Talker returned PCM, and each inserted gap matched the sample count and the zero bytes on the wire.",
         "candidate": {"value": len(complete), "denominator": count * len(plan["arms"])}},
        {"group": "Streaming PCM", "name": "First gap ordered at every nonzero strength",
         "detail": "Stock, half, unit and 1.5× strength on the same registered junction.",
         "candidate": {"value": sum(row["ordered"] for row in captured["comparisons"]), "denominator": count}},
        {"group": "Streaming PCM", "name": "Stock and zero WAVs match",
         "detail": "Full waveform identity across two live requests on the same engine.",
         "candidate": {"value": sum(row["equal_stock_zero_pcm"] for row in captured["comparisons"]), "denominator": count}},
        {"group": "Streaming PCM", "name": "First PCM after first submitted text", "unit": "ms",
         "detail": "Median on the private loopback WebSocket. The continuation was sent after the first PCM arrived.",
         "baseline": {"value": {"source": "timing", "pointer": "/first_pcm_ms_by_arm/stock"}},
         "candidate": {"value": {"source": "timing", "pointer": "/first_pcm_ms_by_arm/unit"}}},
        {"group": "Cancellation", "name": "PCM received after sending cancel", "unit": "samples",
         "detail": "The replay sent cancel from the client at the first adjustable gap. These samples arrived before the worker reported completion.",
         "candidate": {"value": {"source": "timing", "pointer": "/cancellation/received_pcm_after_cancel_samples"}}},
    ]
    if cancellation["reached_gap"]:
        metrics.append({"group": "Cancellation", "name": "Cancel to worker completion", "unit": "ms",
                        "detail": "Measured from the client's cancel send to the worker completion on the same WebSocket.",
                        "candidate": {"value": {"source": "timing", "pointer": "/cancellation/stop_to_done_ms"}}})
    write_json(args.out, {"schema": 1, "title": "Phosphor incremental segment pacing", "date": args.date,
                          "scope": captured["scope"], "summary": "Learned silent gap durations on the original Talker.",
                          "arms": {"baseline": "Stock", "candidate": "Unit strength"},
                          "setup": [{"label": "Voice", "value": "Pinned original Talker baked clone"},
                                    {"label": "Cohort", "value": f"{count} held scripts and five streaming arms"}],
                          "sources": {"timing": {"label": "Frozen incremental request and PCM receipt",
                                                 "path": args.capture.name, "sha256": args.capture_sha256}},
                          "method": ["Begin the continuation after the first PCM packet.",
                                     "Interleave stock, zero, half, unit and strong controls on the same worker.",
                                     "Check the measured silent packet bytes and the sample count for each junction."],
                          "qualifications": [{"name": "Physical speaker interruption", "detail": "Requires deployed microphone, turn handling and playout measurements."},
                                             {"name": "Listener naturalness", "detail": "Requires independent blinded ratings."}],
                          "metrics": metrics,
                          "audio": {"selection": "All available WAVs from the registered streaming attempts.", "examples": examples}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler, paths, pinned in (("reserve", reserve, ("fit", "segments"), ("panel",)),
                                         ("capture", capture, ("fit",), ("plan",)),
                                         ("review", review, ("held-panel", "qualification"), ("plan", "capture")),
                                         ("presentation", presentation, (), ("plan", "capture"))):
        command = commands.add_parser(name)
        for path in (*paths, *pinned, "out"):
            command.add_argument(f"--{path}", type=Path, required=True)
        for path in pinned:
            command.add_argument(f"--{path}-sha256", required=True)
        if name == "capture":
            command.add_argument("--url", required=True)
        elif name == "presentation":
            command.add_argument("--date", required=True)
        command.set_defaults(handler=handler)
    args = cli.parse_args()
    args.handler(args)
