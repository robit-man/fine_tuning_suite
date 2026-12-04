"""Build the exact Phosphor preview in a fresh local Ollama model store."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen_omni_adapters.phosphor_assets import (
    PHOSPHOR_LAYER_TYPE,
    PHOSPHOR_TAG,
    PROJECTOR_SHA256,
    WEIGHT_SHA256,
    file_sha256,
    pack_phosphor_layer,
    verify_phosphor_layer,
)

MANIFEST_SHA256 = "8354548084ce16913044c4e3add199595729fd0c3289359d7ca3ed4e05519ae6"
SPEECH_SHA256 = "b3747319f8e0b6213e979fb02e4bafaab372de84732ea53f37f4a1adff65d428"
LICENSE_SHA256 = "283ea6cc2997a1a70da0049e09adf9317bb60ca1b51279b65196b83a69e1996b"
PARAMS = b'{"num_ctx":8192}\n'
CONFIG = {
    "model_format": "gguf",
    "model_family": "inkling2_loop",
    "model_families": ["inkling2_loop"],
    "model_type": "26.1B",
    "file_type": "IQ3_XXS",
    "renderer": "inkling2",
    "parser": "inkling2",
    "requires": "0.40.18",
}


def store_layer(blobs: Path, media: str, source: Path, pin: str | None = None) -> dict:
    digest = file_sha256(source)
    if pin is not None and digest != pin:
        raise ValueError(f"Phosphor input differs from its pinned SHA-256: {source}")
    destination = blobs / f"sha256-{digest}"
    try:
        os.link(source.resolve(strict=True), destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)
    if file_sha256(destination) != digest:
        raise ValueError(f"staged layer failed verification: {destination.name}")
    return {"mediaType": media, "digest": f"sha256:{digest}", "size": destination.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--projector", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True, help="Verified standalone speech layout")
    parser.add_argument("--source-archive", type=Path, required=True, help="Pinned upstream speech source archive")
    parser.add_argument("--license", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New Ollama model store")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("output store already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".phosphor-stage-", dir=args.out.parent) as temporary:
        stage = Path(temporary)
        store = stage / "models"
        blobs = store / "blobs"
        blobs.mkdir(parents=True)
        config = stage / "config.json"
        config.write_text(json.dumps(CONFIG, separators=(",", ":")), encoding="utf-8")
        params = stage / "params.json"
        params.write_bytes(PARAMS)
        speech = stage / "phosphor-speech.tar"
        pack_phosphor_layer(speech, args.speech, args.source_archive)
        verify_phosphor_layer(speech)
        manifest = {
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": store_layer(blobs, "application/vnd.docker.container.image.v1+json", config),
            "layers": [
                store_layer(blobs, "application/vnd.ollama.image.model", args.language, WEIGHT_SHA256),
                store_layer(blobs, "application/vnd.ollama.image.projector", args.projector, PROJECTOR_SHA256),
                store_layer(blobs, "application/vnd.ollama.image.license", args.license, LICENSE_SHA256),
                store_layer(blobs, "application/vnd.ollama.image.params", params),
                store_layer(blobs, PHOSPHOR_LAYER_TYPE, speech, SPEECH_SHA256),
            ],
            "runner": "llamacpp",
            "format": "gguf",
        }
        repository, tag = PHOSPHOR_TAG.rsplit(":", 1)
        filename = Path("manifests-v2") / "ollama.com" / repository / tag
        path = store / filename
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        if file_sha256(path) != MANIFEST_SHA256:
            raise ValueError("staged Phosphor manifest differs from the preview revision")
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        store.rename(args.out)
    print(json.dumps({"tag": PHOSPHOR_TAG, "manifest": str(args.out / filename), "sha256": MANIFEST_SHA256}))


if __name__ == "__main__":
    main()
