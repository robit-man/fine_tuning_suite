"""Render registered contextual pronunciation examples through the original Talker."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic
from urllib.request import urlopen
import wave

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech, SophonSpeechError


def worker_identity(pid, port, audit_sha256, conditioning_sha256):
    proc = Path(f"/proc/{pid}")
    argv = proc.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
    if not any(value.endswith("/clone_worker.py") for value in argv) or argv[argv.index("--port") + 1] != str(port):
        raise ValueError("The registered PID is not the expected Talker clone worker")
    if argv[argv.index("--audit-sha256") + 1] != audit_sha256:
        raise ValueError("Talker worker announced a different native audit")
    audit = read_pinned(Path(argv[argv.index("--audit") + 1]), audit_sha256)
    if audit["conditioning"]["sha256"] != conditioning_sha256:
        raise ValueError("Talker worker does not use the expected default voice")
    if "--segment-pacing-fit" in argv:
        raise ValueError("The frozen baseline requires the original unmodified Talker route")
    start_ticks = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=4) as response:
        health = json.load(response)
    if not health.get("ok"):
        raise ValueError("The registered Talker did not report readiness")
    return {"pid": pid, "start_ticks": start_ticks, "port": port, "health": health,
            "audit_sha256": audit_sha256, "conditioning_sha256": conditioning_sha256,
            "source_revision": audit["source_revision"], "gpu_uuid": argv[argv.index("--gpu") + 1],
            "scope_mib": int(argv[argv.index("--memory-mib") + 1])}


def capture(args):
    registered = read_pinned(args.registration, args.registration_sha256)
    cases = registered["cases"]
    if not cases or len({clip["case"] for clip in cases}) != len(cases):
        raise ValueError("The baseline requires distinct registered contexts")
    identity = worker_identity(args.pid, args.port, args.audit_sha256, args.conditioning_sha256)
    args.out.mkdir()
    folder = args.out / "audio"
    folder.mkdir()
    write_json(args.out / "worker.json", identity)
    talker = SophonSpeech(f"ws://127.0.0.1:{args.port}/tts", refresh_on_pcm=True)
    recordings, failures = [], []
    with (args.out / "attempts.jsonl").open("x", buffering=1) as journal:
        for index, clip in enumerate(cases, 1):
            case = clip["case"]
            if Path(case).name != case or case in (".", "..") or digest(Path(clip["file"])) != clip["sha256"]:
                raise ValueError(f"Invalid baseline lineage for {case}")
            if worker_identity(args.pid, args.port, args.audit_sha256, args.conditioning_sha256) != identity:
                raise ValueError("The original Talker process changed during baseline capture")
            started = monotonic()
            frames, first_pcm_ms = [], None
            try:
                for frame in talker.frames(clip["text_normalized"], "en"):
                    if first_pcm_ms is None and any(frame):
                        first_pcm_ms = 1000 * (monotonic() - started)
                    frames.append(frame)
                pcm = b"".join(frames)
                if len(pcm) % 2 or not pcm or first_pcm_ms is None:
                    raise SophonSpeechError("Original Talker returned missing or malformed PCM")
            except (SophonSpeechError, ValueError) as exc:
                status = "failed"
                failures.append({"case": case, "source_audio_sha256": clip["sha256"], "error": str(exc)})
                item = failures[-1]
            else:
                status = "captured"
                dest = folder / f"{case}.wav"
                with wave.open(str(dest), "wb") as wav:
                    wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                item = {**clip, "source_audio_sha256": clip["sha256"], "file": str(dest.resolve()),
                        "sha256": digest(dest), "samples": len(pcm) // 2, "first_pcm_ms": first_pcm_ms,
                        "render_ms": 1000 * (monotonic() - started)}
                recordings.append(item)
            journal.write(json.dumps({"status": status, **item}) + "\n")
            print(f"{index}/{len(cases)} {case} {status}", flush=True)
    write_json(args.out / "registration.json", {
        "scope": "Original default voice, digital PCM through the resident native Talker WebSocket",
        "source_registration_sha256": args.registration_sha256, "worker": identity,
        "teacher": registered["teacher"], "attempted": len(cases), "failures": failures, "cases": recordings,
    })
    write_json(args.out / "ctc-input.json", {"review": [
        {"parent": row["case"], "annotation": row["text_normalized"], "review_stratum": row["role"],
         "speaker": row["speaker"], "playback": {"file": row["file"], "sha256": row["sha256"]}}
        for row in recordings]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--conditioning-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    capture(parser.parse_args())
