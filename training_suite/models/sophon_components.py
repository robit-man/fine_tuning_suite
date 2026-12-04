"""Verify the pinned Sophon E2E weights and lay out the standalone speech worker."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

SCHEMA = "robit.sophon-omni-sources.v1"
SPEECH_FILES = frozenset({
    "e2/config.json", "e2/hift.safetensors", "e2/model.safetensors",
    "talker220/config.json", "talker220/embed.safetensors",
    "talker220/model.safetensors", "talker220/tokenizer.json",
    "talker220/tokenizer_config.json", "voices/chelsie.safetensors",
    "thinker/config.json", "thinker/tokenizer.json", "thinker/tokenizer_config.json",
    "thinker/added_tokens.json", "thinker/special_tokens_map.json",
    "thinker/merges.txt", "thinker/vocab.json",
})


def extract_speech_assets(snapshot: Path, manifest: Path, output: Path, *, materialize: bool = False) -> dict:
    """Verify each input and create a new standalone speech model layout."""
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or source.get("schema") != SCHEMA:
        raise ValueError("invalid Sophon source manifest schema")
    speech = source.get("standalone_speech") or {}
    artifacts = speech.get("files") or {}
    if not isinstance(artifacts, dict) or artifacts.keys() != SPEECH_FILES:
        raise ValueError("Sophon speech manifest does not match the standalone layout")
    verified: dict[str, Path] = {}
    for name, entry in sorted(artifacts.items()):
        if not isinstance(entry, dict):
            raise ValueError(f"invalid manifest entry for {name}")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"missing SHA-256 for {name}")
        path = (snapshot / name).resolve(strict=True)
        if not path.is_file() or path.stat().st_size != entry.get("size"):
            raise ValueError(f"Sophon asset size mismatch for {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha:
            raise ValueError(f"Sophon asset SHA-256 mismatch for {name}")
        verified[name] = path

    receipt = {
        "schema": "robit.sophon-extraction.v1",
        "repository": speech.get("repository"),
        "revision": speech.get("revision"),
        "layout": str(output.resolve()),
        "files": artifacts,
    }
    if not receipt["repository"] or not receipt["revision"]:
        raise ValueError("Sophon snapshot repository and revision are required")
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name, path in verified.items():
            location = name.replace("thinker/", "base/", 1) if name.startswith("thinker/") else name
            target = output / location
            target.parent.mkdir(parents=True, exist_ok=True)
            if materialize:
                shutil.copyfile(path, target)
            else:
                target.symlink_to(path)
        (output / "extraction.json").write_text(json.dumps(receipt, indent=2) + "\n")
    except OSError:
        shutil.rmtree(output)
        raise
    return receipt
