"""Stage and verify a portable local Inkling and Sophon preservation candidate."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from training_suite.models.sophon_components import SPEECH_FILES, extract_speech_assets

SCHEMA = "robit.sophon-omni-preservation-bundle.v1"
LANGUAGE = "inkling/Inkling-2-Mini-IQ4_XS.gguf"
PROJECTOR = "inkling/comprehension-projector.gguf"
SOURCE_LOCK = "sources.lock.json"


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _speech_name(name: str) -> str:
    return "speech/" + (name.replace("thinker/", "base/", 1) if name.startswith("thinker/") else name)


def verify_bundle(root: Path) -> dict:
    """Check all required portable files and the candidate's experimental status."""
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("preservation manifest must be a portable regular file")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != SCHEMA or manifest.get("qualification") != "experimental":
        raise ValueError("invalid preservation bundle manifest")
    files = manifest.get("files") or {}
    expected_paths = {LANGUAGE, PROJECTOR, SOURCE_LOCK} | {_speech_name(name) for name in SPEECH_FILES}
    if files.keys() != expected_paths:
        raise ValueError("preservation bundle has a different component inventory")
    canonical = root.resolve(strict=True)
    present = {str(path.relative_to(canonical)) for path in canonical.rglob("*") if path.is_file() or path.is_symlink()}
    if present != expected_paths | {"manifest.json"}:
        raise ValueError("preservation bundle directory has missing or unexpected files")
    for name, entry in files.items():
        path = canonical / name
        if path.is_symlink() or path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"bundle component must be a portable regular file: {name}")
        if path.stat().st_size != entry["size"] or _digest(path) != entry["sha256"]:
            raise ValueError(f"bundle digest or size mismatch: {name}")
    return manifest


def stage_bundle(
    *, snapshot: Path, source_manifest: Path, language: Path, projector: Path,
    suite_revision: str, output: Path,
) -> dict:
    """Copy only the frozen preservation assets into a new verified directory."""
    if not re.fullmatch(r"[0-9a-f]{40}", suite_revision):
        raise ValueError("a full Fine-Tuning Suite source revision is required")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    evidence = json.loads(source_manifest.read_text())
    release = evidence["ollama"]["inkling-2-mini-omni-iq4-xs"]
    model_layer, = [layer for layer in release["layers"] if layer["mediaType"] == "application/vnd.ollama.image.model"]
    lang_digest = model_layer["digest"].removeprefix("sha256:")
    projector_digest = evidence["datasets"]["inkling_published_holdout"]["combined_projector_sha256"]
    upstream = evidence["standalone_speech"]
    runtime = evidence["local_runtime"]
    pins = {
        "suite_revision": suite_revision,
        "source_manifest_sha256": _digest(source_manifest),
        "inkling": {
            "source_tag": "robit/inkling-2-mini-omni:iq4-xs",
            "manifest_sha256": release["manifest_sha256"],
            "llama_cpp_revision": runtime["inkling_release_llama_cpp"],
            "upstream_weight_license": evidence["hub"]["thinkingmachines/Inkling-2-Mini"]["license"],
        },
        "sophon": {
            "checkpoint": upstream["repository"], "checkpoint_revision": upstream["revision"],
            "runtime_revision": evidence["git"]["adventists-ai/sophon-realtime"],
            "environment": runtime["sophon_standalone"],
            "upstream_weight_license": evidence["hub"][upstream["repository"]]["license"],
        },
    }
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        (bundle / "inkling").mkdir(mode=0o700, parents=True)
        shutil.copyfile(language, bundle / LANGUAGE)
        shutil.copyfile(projector, bundle / PROJECTOR)
        extract_speech_assets(snapshot, source_manifest, bundle / "speech", materialize=True)
        # The portable lock replaces the extraction receipt's absolute source path.
        (bundle / "speech/extraction.json").unlink()
        (bundle / SOURCE_LOCK).write_text(json.dumps(pins, indent=2) + "\n")
        files = {_speech_name(name): value for name, value in upstream["files"].items()}
        files.update({
            LANGUAGE: {"sha256": lang_digest, "size": model_layer["size"]},
            PROJECTOR: {"sha256": projector_digest, "size": projector.stat().st_size},
            SOURCE_LOCK: {"sha256": _digest(bundle / SOURCE_LOCK), "size": (bundle / SOURCE_LOCK).stat().st_size},
        })
        manifest = {
            "schema": SCHEMA, "qualification": "experimental",
            "execution_profile": "Inkling llama.cpp with adapter-mediated original Sophon E2E speech",
            "files": files,
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify_bundle(bundle)
        bundle.rename(output)
    return manifest
