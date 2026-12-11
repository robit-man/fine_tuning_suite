"""Verify the original Talker, acoustic decoder, vocoder, and conditioning ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from training_suite.models.sophon_components import SPEECH_FILES, _read_manifest
from training_suite.training.sophon_voice.data import SAMPLE_RATE

_REQUIRED_SOURCE = (
    "talker220_model.py", "talker220_engine.py", "talker220_server.py", "engine220.py",
    "e2_model.py", "e2v2_stream.py", "e2v2_kvc.py", "hift_abs.py", "ev_tags.py",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require_digest(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"speech audit digest mismatch for {path}")


def verify_speech_assets(model_dir: Path, audit: dict) -> None:
    """Verify an original native model using the audit's selected voice conditioning."""
    expected = {name: asset["sha256"] for name, asset in audit["assets"].items()}
    expected["voices/chelsie.safetensors"] = audit["conditioning"]["sha256"]
    for name, digest in expected.items():
        _require_digest(model_dir / name, digest)


def tensor_inventory(path: Path) -> dict:
    """Read tensor names, dtypes and shapes without allocating the model."""
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as source:
        tensors = {}
        for name in source.keys():
            tensor = source.get_slice(name)
            tensors[name] = {"shape": tensor.get_shape(), "dtype": tensor.get_dtype()}
    return tensors


def _verified_sources(upstream: Path, revision: str) -> dict:
    try:
        head = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", upstream, "status", "--porcelain", "--", "sophon_expressive"],
                                       text=True)
    except subprocess.CalledProcessError as error:
        raise ValueError("speech audit requires the pinned Sophon Git checkout") from error
    if head != revision or diff:
        raise ValueError("speech audit requires the unmodified pinned Sophon engine source")
    engine = upstream / "sophon_expressive"
    artifacts = {str(path.relative_to(engine)): sha256(path) for path in sorted(engine.rglob("*.py"))}
    if any(name not in artifacts for name in _REQUIRED_SOURCE):
        raise ValueError("speech audit is missing native inference modules")
    return artifacts


def audit_speech(*, upstream: Path, revision: str, snapshot: Path, source_manifest: Path,
                 source_manifest_sha256: str, voice: Path, voice_sha256: str) -> dict:
    _require_digest(source_manifest, source_manifest_sha256)
    source = _read_manifest(source_manifest)
    if snapshot.name != source["revision"]:
        raise ValueError("speech audit snapshot path differs from the pinned model revision")
    code = _verified_sources(upstream, revision)
    artifacts = {}
    for name in sorted(SPEECH_FILES):
        if name.startswith("thinker/"):
            continue
        path = snapshot / name
        entry = source["files"][name]
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"speech audit inventory size mismatch for {name}")
        _require_digest(path, entry["sha256"])
        artifacts[name] = dict(entry)
        if path.suffix == ".safetensors":
            artifacts[name]["tensors"] = tensor_inventory(path)

    _require_digest(voice, voice_sha256)
    conditioning = tensor_inventory(voice)
    talker = artifacts["talker220/model.safetensors"]["tensors"]
    embedding = artifacts["talker220/embed.safetensors"]["tensors"]["emb"]["shape"]
    latent_width, hidden_width = talker["out.weight"]["shape"]
    flow_width, = talker["fm.out.bias"]["shape"]
    if (latent_width != talker["mu"]["shape"][0] or talker["sd"]["shape"] != [latent_width]
            or talker["fm.U"]["shape"] != [latent_width, latent_width]
            or any(talker[name]["shape"] != [latent_width] for name in ("fm.mu", "fm.ws"))):
        raise ValueError("native Talker latent normalization tensors disagree with its output head")
    languages = ("en", "zh")
    for language in languages:
        mel = conditioning[f"prompt_mel.{language}"]["shape"]
        mu = conditioning[f"prompt_mu.{language}"]["shape"]
        speaker = conditioning[f"spk.{language}"]["shape"]
        if len(mel) != 3 or mel != mu or mel[:2] != [1, 80] or speaker != [1, 192]:
            raise ValueError(f"incompatible native decoder conditioning layout for {language}")
    return {
        "schema": "robit.sophon-voice-audit.v1",
        "source_revision": revision,
        "model": {"id": source["repository"], "revision": source["revision"]},
        "upstream_sources": code,
        "source_manifest_sha256": source_manifest_sha256,
        "assets": artifacts,
        "conditioning": {"sha256": voice_sha256, "tensors": conditioning},
        "representation": {"text_embedding_shape": embedding, "talker_hidden_width": hidden_width,
                           "native_latent_width": latent_width, "flow_coordinates": flow_width,
                           "sample_rate_hz": SAMPLE_RATE},
        "scope": "Pinned native source and tensor ABI. Target extraction and differentiability require live probes.",
    }


def write_audit(path: Path, audit: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
