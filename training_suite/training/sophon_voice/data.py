"""Verify licensed, split-isolated voice fixtures before audio target extraction."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import wave


MANIFEST_SCHEMA = "robit.sophon-voice-corpus.v1"
RECEIPT_SCHEMA = "robit.sophon-voice-corpus-verification.v1"
HOLDOUT_SCHEMA = "robit.sophon-voice-holdout-index.v1"
SAMPLE_RATE = 24_000
LANES = ("deployable", "research-only")
VOICE_MODES = ("fixed", "multi-speaker", "oracle")
SPLITS = ("train", "dev", "test")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def transcript_digest(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = re.findall(r"[^\W_]+", normalized)
    if not words:
        raise ValueError("transcript must contain spoken text")
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def _require_text(obj, key: str) -> str:
    value = obj[key]
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{key} must be a nonempty trimmed string")
    return value


def _digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _resolve_artifact(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("expected a portable relative artifact path")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"artifact path must stay within the corpus directory: {name}")
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"artifact is outside the corpus or not a regular file: {name}")
    return resolved


def _verify_artifact(root: Path, spec: dict) -> Path:
    name = _require_text(spec, "path")
    expected = _digest(spec["sha256"])
    path = _resolve_artifact(root, name)
    if sha256_file(path) != expected:
        raise ValueError(f"artifact hash mismatch: {name}")
    return path


def inspect_model_audio(path: Path) -> tuple[int, str]:
    """Return frames and exact decoded PCM hash for model-rate mono WAV."""
    pcm = hashlib.sha256()
    chunk_frames = 65_536
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if (wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2
                or wav.getcomptype() != "NONE" or frames <= 0):
            raise ValueError(f"expected nonempty 24 kHz mono PCM16 WAV: {path.name}")
        remaining = frames
        while remaining:
            count = min(remaining, chunk_frames)
            data = wav.readframes(count)
            if len(data) != count * 2:
                raise ValueError(f"truncated PCM data: {path.name}")
            pcm.update(data)
            remaining -= count
    return frames, pcm.hexdigest()


def _check_sources(root: Path, sources: dict, lane: str) -> tuple[dict, dict]:
    if not isinstance(sources, dict) or not sources:
        raise ValueError("the corpus requires pinned sources")
    artifacts, policies = {}, {}
    for source_id, source in sources.items():
        family = _require_text(source, "dataset_family")
        _require_text(source, "revision")
        policy = source["license"]
        license_id = _require_text(policy, "id")
        permission = policy["lane"]
        if permission not in LANES or (lane == "deployable" and permission != lane):
            raise ValueError(f"{source_id}: incompatible license lane {permission}")
        if re.search(r"(?i)(?:^|[-_ ])NC(?:$|[-_ ])", license_id) and permission != "research-only":
            raise ValueError(f"{source_id}: noncommercial license requires the research-only lane")
        if type(policy["evaluation_only"]) is not bool:
            raise ValueError(f"{source_id}: evaluation_only requires an explicit boolean")
        _verify_artifact(root, policy["terms"])
        entries = source["artifacts"]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{source_id}: missing original artifacts")
        paths = set()
        for spec in entries:
            _verify_artifact(root, spec)
            if spec["path"] in paths:
                raise ValueError(f"{source_id}: duplicate source artifact")
            paths.add(spec["path"])
        artifacts[source_id] = paths
        policies[source_id] = (family, policy["evaluation_only"])
    return artifacts, policies


def _load_holdouts(path: Path | None) -> dict:
    fields = ("source_families", "audio_sha256", "pcm_sha256", "text_sha256")
    if path is None:
        return {field: set() for field in fields}
    data = json.loads(path.read_text())
    if data["schema"] != HOLDOUT_SCHEMA or not all(isinstance(data[field], list) for field in fields):
        raise ValueError("invalid voice holdout registry")
    return {
        field: {_digest(value) if field != "source_families" else value for value in data[field]}
        for field in fields
    }


def _claim_split(splits: dict, key, split: str, label: str) -> None:
    if splits.setdefault(key, split) != split:
        raise ValueError(f"{label} appears in multiple splits: {key}")


def validate_manifest(path: Path, *, lane: str, held_out: Path | None = None) -> dict:
    """Check byte identity, declared session splits and license policy before fit."""
    path = path.resolve(strict=True)
    root = path.parent
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest["schema"] != MANIFEST_SCHEMA or lane not in LANES or manifest["lane"] != lane:
        raise ValueError("voice corpus schema or requested lane mismatch")
    mode = manifest["voice_mode"]
    if mode not in VOICE_MODES:
        raise ValueError("unknown voice mode")
    fixed_speaker = _require_text(manifest, "fixed_speaker_id") if mode == "fixed" else None
    transforms = manifest["transforms"]
    if not isinstance(transforms, dict) or not transforms:
        raise ValueError("the corpus requires pinned audio transforms")
    for transform in transforms.values():
        _require_text(transform, "version")
        _require_text(transform, "method")

    artifacts, policies = _check_sources(root, manifest["sources"], lane)
    blocked = _load_holdouts(held_out)
    samples = manifest["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("voice corpus must contain samples")

    ids, sessions, speakers, transcripts, originals = {}, {}, {}, {}, set()
    audio_hashes, pcm_hashes = set(), set()
    frames_by_split, count_by_split, styles, languages = Counter(), Counter(), Counter(), Counter()
    for row in samples:
        key = _require_text(row, "id")
        if key in ids:
            raise ValueError(f"duplicate sample ID: {key}")
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"{key}: invalid voice split")
        source_id = _require_text(row, "source")
        family, eval_only = policies[source_id]
        if split == "train" and (mode == "oracle" or eval_only):
            raise ValueError(f"{key}: evaluation-only audio cannot enter training")
        if family in blocked["source_families"]:
            raise ValueError(f"{key}: source family reserved by a previous holdout")
        if row["transform"] not in transforms:
            raise ValueError(f"{key}: unpinned audio transform")

        speaker = _require_text(row, "speaker_id")
        session = _require_text(row, "session_id")
        speaker_session = (speaker, session)
        if fixed_speaker is None:
            _claim_split(speakers, speaker, split, "speaker")
        elif speaker != fixed_speaker:
            raise ValueError(f"{key}: unexpected speaker for fixed-voice corpus")
        _claim_split(sessions, speaker_session, split, "recording session")

        origin = row["origin"]
        if origin["artifact"] not in artifacts[source_id]:
            raise ValueError(f"{key}: unpinned original recording artifact")
        recording = (family, _require_text(origin, "recording_key"))
        if recording in originals:
            raise ValueError(f"{key}: duplicate original recording")
        originals.add(recording)

        transcript = transcript_digest(_require_text(row, "text_verbatim"))
        _claim_split(transcripts, transcript, split, "normalized transcript")
        if transcript in blocked["text_sha256"]:
            raise ValueError(f"{key}: transcript belongs to a previous holdout")
        audio = row["audio"]
        frames, pcm = inspect_model_audio(_verify_artifact(root, audio))
        if pcm != _digest(audio["pcm_sha256"]) or type(audio["frames"]) is not int or frames != audio["frames"]:
            raise ValueError(f"{key}: waveform digest or frame count mismatch")
        if pcm in pcm_hashes or audio["sha256"] in audio_hashes:
            raise ValueError(f"{key}: duplicate waveform")
        if pcm in blocked["pcm_sha256"] or audio["sha256"] in blocked["audio_sha256"]:
            raise ValueError(f"{key}: waveform belongs to a previous holdout")
        pcm_hashes.add(pcm)
        audio_hashes.add(audio["sha256"])
        style = _require_text(row, "style")
        language = _require_text(row, "language")
        styles[style] += 1
        languages[language] += 1
        frames_by_split[split] += frames
        count_by_split[split] += 1
        ids[key] = (row.get("reference_id"), speaker_session, split, transcript)

    for key, (reference, speaker_session, split, transcript) in ids.items():
        if reference is None:
            continue
        if reference not in ids or reference == key:
            raise ValueError(f"{key}: conditioning reference must be a distinct archived sample")
        _, ref_session, ref_split, ref_text = ids[reference]
        if (speaker_session[0] != ref_session[0] or speaker_session == ref_session
                or split != ref_split or transcript == ref_text):
            raise ValueError(f"{key}: reference requires the same speaker and split in a different session with different words")

    return {
        "schema": RECEIPT_SCHEMA,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "prior_holdouts_sha256": sha256_file(held_out) if held_out else None,
        "lane": lane,
        "voice_mode": mode,
        "sample_rate_hz": SAMPLE_RATE,
        "samples": len(ids),
        "sessions": len(sessions),
        "speakers": len({item[1][0] for item in ids.values()}),
        "styles": dict(styles),
        "languages": dict(languages),
        "splits": {
            split: {"samples": count_by_split[split], "audio_seconds": frames_by_split[split] / SAMPLE_RATE}
            for split in SPLITS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--lane", required=True, choices=LANES)
    parser.add_argument("--held-out", type=Path, help="Prior frozen holdout index")
    parser.add_argument("--out", type=Path, help="New verification receipt path")
    args = parser.parse_args()
    try:
        receipt = validate_manifest(args.manifest, lane=args.lane, held_out=args.held_out)
        result = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(result)
        else:
            print(result, end="")
    except (OSError, EOFError, ValueError, KeyError, TypeError, wave.Error) as exc:
        parser.exit(2, f"voice corpus verification failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
