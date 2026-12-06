"""Acquire audio named by the official ICSI headset manifest and verify its native timeline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
from urllib.parse import urlsplit
import wave

from inventory_icsi_floor_acts import digest


def published_channels(path):
    available = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = shlex.split(line)
        if len(parts) == 2 and parts[0] == "wget":
            continue
        command, option, folder, url = parts
        meeting = Path(folder).name
        address = urlsplit(url)
        source = Path(address.path)
        if ((command, option) != ("wget", "-P") or address.hostname != "groups.inf.ed.ac.uk"
                or address.scheme != "https" or address.query or address.fragment
                or source.parent.name != meeting or not source.stem.startswith("chan") or source.suffix != ".sph"):
            raise ValueError("publisher manifest entry does not name an official ICSI SPH channel")
        key = meeting, "c" + source.stem[4:]
        if key in available:
            raise ValueError(f"duplicate publisher channel: {key}")
        available[key] = url
    return available


def prepare_channel(root, meeting, channel, source):
    name = f"{meeting}-{channel}"
    sph = root / "sph" / f"{name}.sph"
    wav = root / "headsets" / f"{name}.wav"
    if not sph.is_file():
        temporary = sph.with_suffix(".part")
        subprocess.run(["curl", "--proto", "=https", "--fail", "--location", "--retry", "2", "--max-time", "150",
                        "--silent", "--show-error", source, "-o", str(temporary)], check=True)
        temporary.replace(sph)
    with sph.open("rb") as stream:
        header = stream.read(1024)
    if not header.startswith(b"NIST_1A\n"):
        raise ValueError(f"source channel is not a NIST sphere file: {name}")
    temporary = wav.with_suffix(".part")
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(sph),
                    "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "wav", str(temporary)], check=True)
    with wave.open(str(temporary), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, 16_000):
            raise ValueError(f"ICSI channel is not mono PCM16 at the native 16 kHz rate: {name}")
        frames = audio.getnframes()
    sample_count = next(int(line.split()[2]) for line in header.splitlines() if line.startswith(b"sample_count "))
    if frames != sample_count:
        raise ValueError(f"decoded headset length differs from the source header: {name}")
    temporary.replace(wav)
    return {"meeting": meeting, "channel": channel, "sph": str(sph.relative_to(root)), "sph_sha256": digest(sph),
            "path": str(wav.relative_to(root)), "sha256": digest(wav), "frames": frames, "sample_rate": 16_000,
            "url": source}


def stage(manifest, index, root, meetings, *, allow_missing_channels=False):
    available = published_channels(manifest)
    folded = {(meeting, channel.casefold()): url for (meeting, channel), url in available.items()}
    if len(folded) != len(available):
        raise ValueError("publisher manifest is ambiguous under channel case folding")
    labels = json.loads(index.read_text())["rows"]
    required = {(row["meeting"], channel) for row in labels if row["meeting"] in meetings
                for channel in [row["channel"], *row["other_channels"]]}
    available = {key: folded[key[0], key[1].casefold()] for key in required
                 if (key[0], key[1].casefold()) in folded}
    missing = required - available.keys()
    if {meeting for meeting, _ in available} != set(meetings) or (missing and not allow_missing_channels):
        raise ValueError("selected annotation channels are missing from the publisher manifest")
    pins = {"source": "ICSI Meeting Corpus via University of Edinburgh", "license": "CC-BY-4.0",
            "annotations_sha256": digest(index), "publisher_urls_sha256": digest(manifest)}
    if missing:
        pins["unavailable_annotation_channels"] = [list(key) for key in sorted(missing)]
    required = available.keys()
    inventory = root / "headset-inventory.json"
    if inventory.is_file():
        data = json.loads(inventory.read_text())
        tracks = data["tracks"]
        if any(data.get(key) != value for key, value in pins.items()) or len(tracks) != len(required):
            raise ValueError("headset directory already contains a different ICSI cohort")
        if {(row["meeting"], row["channel"]) for row in tracks} != required:
            raise ValueError("existing ICSI headset channel inventory differs from the selected annotations")
        for row in tracks:
            if (digest(root / row["path"]) != row["sha256"] or digest(root / row["sph"]) != row["sph_sha256"]
                    or row["url"] != available[row["meeting"], row["channel"]]):
                raise ValueError(f"existing source or decoded headset changed: {row['path']}")
    else:
        for folder in ("sph", "headsets"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as workers:
            tracks = list(workers.map(lambda key: prepare_channel(root, *key, available[key]), sorted(required)))
        with inventory.open("x") as output:
            json.dump({**pins, "tracks": tracks}, output, indent=2)
            output.write("\n")
    print(json.dumps({"channels_verified": len(tracks), "meetings": sorted(meetings)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "index", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--meeting", action="append", required=True)
    parser.add_argument("--allow-missing-channels", action="store_true",
                        help="Retain the available channels and record every unmatched annotation channel")
    args = parser.parse_args()
    stage(args.manifest, args.index, args.output, frozenset(args.meeting),
          allow_missing_channels=args.allow_missing_channels)


if __name__ == "__main__":
    main()
