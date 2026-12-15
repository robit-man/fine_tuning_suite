"""Acquire the same-reader human audio for one verified native affect cohort."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import subprocess
import wave

from audit_opening_breath import digest, read_pinned, write_json
from qualify_native_affect import cohort, verify_release


def acquire(out, hold, name):
    access_path = out / "access.json"
    access = read_pinned(access_path, digest(access_path))
    plan = read_pinned(hold, access["hold_sha256"])
    cases = cohort(plan, name)
    reference = out / "human/registration.json"
    registration_pin = digest(reference)
    registration = read_pinned(reference, registration_pin)
    style_order = ["neutral", *plan["styles"]]
    if (access["cohort"] != name or not access["condition_sha256"] or registration["cohort"] != name
            or registration["hold_sha256"] != access["hold_sha256"] or registration["revision"] != plan["revision"]
            or registration["cases"] != list(cases.values()) or registration["style_order"] != style_order):
        raise ValueError("The acquisition receipt does not match the frozen and authorized cohort")
    if name == "reserve":
        released = verify_release(Path(access["development"]), access["hold_sha256"], access["fit_sha256"],
                                  access["condition_sha256"], access.get("strength_schedule_sha256"))
        if released != access["development_decision_sha256"]:
            raise ValueError("Reserve requires the same passing development decision before opening audio")
    capture_registered(out, cases, plan["revision"], style_order, registration_pin, name)


def capture_registered(out, cases, revision, style_order, registration_pin, name):
    """Read precisely the supplied registered takes after the caller checks its access gate."""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    groups = defaultdict(lambda: defaultdict(list))
    for ident, case in cases.items():
        for style in style_order:
            take = case["takes"][style]
            groups[take["shard"]][take["group"]].append((ident, case, style, take))
    raw = out / "human/original"
    audio = out / "human/pcm"
    raw.mkdir(mode=0o700)
    audio.mkdir(mode=0o700)
    source = f"datasets/jspaulsen/esd@{revision}"
    filesystem = HfFileSystem(token=False)
    records, hashes = [], set()
    expected = len(cases) * len(style_order)
    for shard, row_groups in sorted(groups.items()):
        path = f"{source}/data/train-{shard:05d}-of-00007.parquet"
        with filesystem.open(path, "rb", block_size=1024 * 1024, cache_type="none") as stream:
            parquet = pq.ParquetFile(stream)
            for group, takes in sorted(row_groups.items()):
                columns = ["transcript", "emotion", "speaker_id", "language"]
                table = parquet.read_row_group(group, columns=["audio", *columns])
                for ident, case, style, take in takes:
                    values, = table.slice(take["offset"], 1).to_pylist()
                    payload = values["audio"]["bytes"]
                    if (any(values[key] != take[key] for key in columns) or not payload
                            or len(payload) > 1_000_000 or payload[:4] != b"RIFF"):
                        raise ValueError("A source waveform or its registered metadata changed")
                    payload_sha = sha256(payload).hexdigest()
                    if payload_sha in hashes:
                        raise ValueError("A source recording was reused in this cohort")
                    hashes.add(payload_sha)
                    name_on_disk = f"{ident}-{style}.wav"
                    original, converted = raw / name_on_disk, audio / name_on_disk
                    original.write_bytes(payload)
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(original), "-ac", "1", "-ar", "24000",
                                    "-c:a", "pcm_s16le", str(converted)], check=True)
                    with wave.open(str(converted), "rb") as clip:
                        frames = clip.getnframes()
                    records.append({"case": ident, "speaker": case["speaker"], "script_sha256": case["script_sha256"],
                                    "style": style, "source_sha256": payload_sha, "frames": frames,
                                    "file": f"pcm/{name_on_disk}", "sha256": digest(converted)})
                    print(f"progress {len(records)}/{expected} {name} PCM {ident}-{style}", flush=True)
    if len(records) != expected:
        raise ValueError("The waveform cohort does not have every registered take")
    write_json(out / "human/audio.json", {"input_registration_sha256": registration_pin, "audio": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hold", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "reserve"), default="development")
    args = parser.parse_args()
    acquire(args.out, args.hold, args.cohort)
