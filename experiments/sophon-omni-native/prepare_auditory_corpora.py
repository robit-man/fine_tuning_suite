"""Freeze source-grouped environmental-sound and speaker-held-out digit recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import wave
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

ESC_REPO = "https://github.com/karolpiczak/ESC-50"
ESC_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
DIGIT_REPO = "https://github.com/Jakobovski/free-spoken-digit-dataset"
DIGIT_REVISION = "d6938f9bf1545aa66d8489fc9f1385a7abd64282"
DIGIT_SPEAKERS = {
    "george": "train", "jackson": "train", "lucas": "train", "nicolas": "train",
    "theo": "validation", "yweweler": "test",
}


def git_tree(root: Path, revision: str, *paths: str) -> dict[str, str]:
    result = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
    if result.strip() != revision:
        raise ValueError(f"unexpected source revision in {root}")
    tree = subprocess.check_output(["git", "-C", str(root), "ls-tree", "-rz", "HEAD", "--", *paths])
    entries = {}
    for line in tree.rstrip(b"\0").split(b"\0"):
        object_type, name = line.decode().split("\t", 1)
        mode, kind, digest = object_type.split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"unexpected Git entry for {name}")
        entries[name] = digest
    return entries


def pinned_bytes(root: Path, tree: dict[str, str], name: str) -> bytes:
    path = root / name
    if not path.resolve().is_relative_to(root) or path.is_symlink() or name not in tree:
        raise ValueError(f"untracked or non-regular source asset {name}")
    payload = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if digest != tree[name]:
        raise ValueError(f"source Git blob mismatch for {name}")
    return payload


def recording(root: Path, tree: dict[str, str], name: str, rate: int) -> dict:
    payload = pinned_bytes(root, tree, name)
    with wave.open(io.BytesIO(payload)) as wav:
        frames = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, rate, "NONE"):
            raise ValueError(f"unexpected PCM layout for {name}")
        if frames <= 0 or len(wav.readframes(frames)) != frames * 2:
            raise ValueError(f"truncated or empty PCM for {name}")
    return {"audio": name, "sha256": hashlib.sha256(payload).hexdigest(), "sample_rate_hz": rate, "frames": frames}


def esc_rows(root: Path) -> tuple[list[dict], dict]:
    tree = git_tree(root, ESC_REVISION, "audio", "meta/esc50.csv", "LICENSE")
    labels = pinned_bytes(root, tree, "meta/esc50.csv")
    license_body = pinned_bytes(root, tree, "LICENSE")
    rows = []
    group_folds = defaultdict(set)
    files = set()
    for item in csv.DictReader(io.StringIO(labels.decode())):
        fold, group = int(item["fold"]), item["src_file"]
        name = "audio/" + item["filename"]
        match = re.fullmatch(r"audio/([1-5])-([0-9]+)-([A-Z])-([0-9]+)\.wav", name)
        exact_metadata = (item["fold"], group, item["take"], item["target"])
        if match is None or match.groups() != exact_metadata or name in files or item["esc10"] not in {"True", "False"}:
            raise ValueError(f"invalid ESC-50 metadata for {name}")
        files.add(name)
        group_folds[group].add(fold)
        subset = item["esc10"] == "True"
        rows.append({
            "id": "esc50:" + item["filename"].removesuffix(".wav"),
            "corpus": "esc50", "label": item["category"], "fold": fold,
            "group_id": "freesound:" + group,
            "esc10": subset, "source_license": "CC-BY-3.0" if subset else "CC-BY-NC-3.0",
            **recording(root, tree, name, 44_100),
        })
    found = {p.relative_to(root).as_posix() for p in (root / "audio").glob("*.wav")}
    if files != found or len(rows) != 2000 or sum(row["esc10"] for row in rows) != 400:
        raise ValueError("unexpected ESC-50 inventory")
    if any(row["frames"] != 5 * 44_100 for row in rows):
        raise ValueError("unexpected ESC-50 duration")
    for row in rows:
        group = row["group_id"].removeprefix("freesound:")
        row["split"] = {4: "validation", 5: "test"}.get(max(group_folds[group]), "train")
    return rows, {
        "repository": ESC_REPO, "revision": ESC_REVISION,
        "labels_sha256": hashlib.sha256(labels).hexdigest(), "license_sha256": hashlib.sha256(license_body).hexdigest(),
        "split": "Folds 1–3 train, fold 4 validation, fold 5 test. Assign a source group to its latest fold.",
        "official_cross_fold_groups": {group: sorted(folds) for group, folds in group_folds.items() if len(folds) > 1},
    }


def digit_rows(root: Path) -> tuple[list[dict], dict]:
    tree = git_tree(root, DIGIT_REVISION, "recordings", "README.md")
    license_body = pinned_bytes(root, tree, "README.md")
    rows = []
    for name in sorted(tree.keys() - {"README.md"}):
        match = re.fullmatch(r"recordings/([0-9])_([a-z]+)_([0-9]+)\.wav", name)
        if match is None:
            raise ValueError(f"invalid FSDD recording name {name}")
        digit, speaker, index = match.groups()
        if speaker not in DIGIT_SPEAKERS or not 0 <= int(index) < 50:
            raise ValueError(f"unexpected FSDD speaker or sample number in {name}")
        rows.append({
            "id": "fsdd:" + Path(name).stem,
            "corpus": "fsdd", "label": digit, "split": DIGIT_SPEAKERS[speaker],
            "group_id": "speaker:" + speaker,
            "official_split": "test" if int(index) < 5 else "train",
            "source_license": "CC-BY-SA-4.0",
            **recording(root, tree, name, 8000),
        })
    found = {p.relative_to(root).as_posix() for p in (root / "recordings").glob("*.wav")}
    counts = Counter((row["group_id"], row["label"]) for row in rows)
    if len(rows) != 3000 or {row["audio"] for row in rows} != found or set(counts.values()) != {50}:
        raise ValueError("unexpected FSDD inventory")
    return rows, {
        "repository": DIGIT_REPO, "revision": DIGIT_REVISION,
        "license_readme_sha256": hashlib.sha256(license_body).hexdigest(),
        "split": "Speaker-held-out research split with the upstream index split retained separately.",
        "speakers": DIGIT_SPEAKERS,
    }


def prepare(esc_root: Path, digit_root: Path, output: Path) -> dict:
    esc, esc_source = esc_rows(esc_root.resolve())
    digits, digit_source = digit_rows(digit_root.resolve())
    rows = sorted(esc + digits, key=lambda row: row["id"])
    groups = {}
    hashes = {}
    for row in rows:
        if (groups.setdefault(row["group_id"], row["split"]) != row["split"]
                or hashes.setdefault(row["sha256"], row["split"]) != row["split"]):
            raise ValueError(f"cross-split source overlap for {row['id']}")
    manifest = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in rows)
    report = {
        "schema": "robit.sophon-auditory-corpora.v1",
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "sources": {"esc50": esc_source, "fsdd": digit_source},
        "counts": _split_counts(rows),
        "esc10_counts": _split_counts(row for row in esc if row["esc10"]),
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "manifest.jsonl").write_bytes(manifest)
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _split_counts(rows: Iterable[dict]) -> dict[str, int]:
    counts = Counter(f"{row['corpus']}/{row['split']}" for row in rows)
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esc50", type=Path, required=True)
    parser.add_argument("--fsdd", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.esc50, args.fsdd, args.out)))


if __name__ == "__main__":
    main()
