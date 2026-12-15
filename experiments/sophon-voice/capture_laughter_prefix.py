"""Test whether sending the neutral prefix first changes words before a laughter span."""

import argparse
import asyncio
from pathlib import Path
from urllib.parse import urlsplit

from audit_opening_breath import digest, read_pinned, write_json
from capture_phosphor_directed import write_pcm
from replay_stream_stop import raw_replay
from training_suite.observatory.client import report


async def capture(args):
    origin = urlsplit(args.url)
    if (
        origin.scheme != "ws"
        or origin.hostname not in ("127.0.0.1", "localhost")
        or origin.path != "/tts"
    ):
        raise ValueError("Use the existing loopback Talker")
    plan = read_pinned(args.plan, args.plan_sha256)
    requests = [
        r for r in plan["requests"] if r["arm"] == "span-tail" and r["word_index"] > 0
    ]
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    workflow = "phosphor-voice-speech-laugh-prefix"
    scope = dict(
        curriculum="phosphor-voice",
        stage="parity-native-e2-mel-laugh-target-support",
        kind="eval",
        title="Test whether the streamed neutral prefix is stable before a later cue",
        resources=[f"path:{args.out}", f"port:{origin.port}", *args.resource],
        total=2 * len(requests),
        unit="waveforms",
    )
    rows = []
    for request in requests:
        prefix, tag, following = request["text"].partition("<laughter>")
        if not all((prefix.strip(), tag, following)):
            raise ValueError("Expected a nonempty prefix followed by a laughter span")
        for arm, chunks in (
            ("whole", ((0, request["text"]),)),
            ("prefix-first", ((0, prefix), (0.24, tag + following))),
        ):
            identifier = f"{request['case']}-{arm}"
            result = dict(
                id=identifier,
                case=request["case"],
                arm=arm,
                reference=request["reference"],
                text=request["text"],
                word_index=request["word_index"],
                status="failed",
            )
            try:
                frames, trace = await raw_replay(args.url, "en", chunks, None, False)
                pcm = b"".join(frames)
                if not pcm:
                    raise ValueError("Original Talker returned no samples")
                path = audio / f"{identifier}.wav"
                write_pcm(path, pcm)
                tx = [x["seconds"] for x in trace["tx"] if x["event"] == "text"]
                before_later = sum(
                    x["samples"]
                    for x in trace["rx"]
                    if len(tx) > 1 and x["seconds"] < tx[1]
                )
                result.update(
                    path=str(path.relative_to(args.out)),
                    sha256=digest(path),
                    samples=len(pcm) // 2,
                    trace=trace,
                    samples_before_later_text=before_later,
                    status="captured",
                )
            except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                result["failure"] = type(exc).__name__
            rows.append(result)
            report(
                workflow,
                **scope,
                status="running",
                done=len(rows),
                log=f"Recorded {identifier}.",
            )
    write_json(
        args.out / "audio-index.json", dict(plan_sha256=args.plan_sha256, rows=rows)
    )
    count = sum(row["status"] == "captured" for row in rows)
    report(
        workflow,
        **scope,
        status="done" if count == len(rows) else "failed",
        done=len(rows),
        log=f"Original continuous PCM for {count}/{len(rows)} attempts. Transport and word evidence are separate.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--url", required=True)
    cli.add_argument("--resource", action="append", default=[])
    asyncio.run(capture(cli.parse_args()))
