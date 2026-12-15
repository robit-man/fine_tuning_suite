"""Make one original-level local PCM audition from a reviewed report and explicit track order."""

import json
import wave
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path


def assemble(report, pin, selections, out):
    data = (report / "results.json").read_bytes()
    if sha256(data).hexdigest() != pin or not selections:
        raise ValueError("Expected an approved results digest and tracks")
    examples = {row["id"]: row for row in json.loads(data)["examples"]}
    audio = bytearray()
    tracks = []
    for key, label in selections:
        entry = examples[key]
        (track,) = [take for take in entry["tracks"] if take["label"] == label]
        path = (report / track["file"]).resolve(strict=True)
        if not path.is_relative_to(report.resolve()):
            raise ValueError("Expected a recording inside the report")
        source = path.read_bytes()
        if sha256(source).hexdigest() != track["sha256"]:
            raise ValueError("Changed audio in the approved report")
        with wave.open(BytesIO(source)) as stream:
            if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (24000, 2, 1):
                raise ValueError("Require 24 kHz mono PCM16")
            frames = stream.readframes(stream.getnframes())
            if not frames or len(frames) != stream.getnframes() * 2:
                raise ValueError("Truncated PCM")
        if tracks:
            audio.extend(bytes(12000 * 2))
        tracks.append(
            {
                "path": str(path),
                "sha256": track["sha256"],
                "group": key,
                "label": label,
                "text": entry["reference"],
                "start_sample": len(audio) // 2,
                "samples": len(frames) // 2,
                "pcm_sha256": sha256(frames).hexdigest(),
            }
        )
        audio.extend(frames)
    out.mkdir(mode=0o700)
    target = out / "continuous.wav"
    with wave.open(str(target), "wb") as dest:
        dest.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        dest.writeframes(audio)
    with wave.open(str(target)) as verify:
        for row in tracks:
            verify.setpos(row["start_sample"])
            if sha256(verify.readframes(row["samples"])).hexdigest() != row["pcm_sha256"]:
                raise ValueError("Source samples changed in the listening stream")
    receipt = {
        "results_sha256": pin,
        "file": target.name,
        "sha256": sha256(target.read_bytes()).hexdigest(),
        "sample_rate_hz": 24000,
        "silence_samples": 12000,
        "tracks": tracks,
    }
    with (out / "playlist.json").open("x") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
    return tracks


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--results-sha256", required=True)
    parser.add_argument("--take", nargs=2, action="append", metavar=("EXAMPLE_ID", "LABEL"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for index, track in enumerate(assemble(args.report, args.results_sha256, args.take, args.out), 1):
        print(index, track["label"], "·", track["text"])
