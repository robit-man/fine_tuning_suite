"""Rebuild a verified Phosphor Ollama store with the pinned three-recording voice."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from qwen_omni_adapters.phosphor_assets import (
    CLONED_DEFAULT_VOICE,
    DEFAULT_VOICE_FILE,
    PHOSPHOR_LAYER_TYPE,
    PHOSPHOR_TAG,
    file_sha256,
    preview_descriptor,
    verify_phosphor_layer,
)
from stage_phosphor_ollama import MANIFEST_SHA256, SPEECH_SHA256, store_layer


def repack_speech(source: Path, voice: Path, output: Path) -> None:
    if (voice.stat().st_size, file_sha256(voice)) != CLONED_DEFAULT_VOICE:
        raise ValueError("expected the qualified three-recording voice profile")
    if file_sha256(source) != SPEECH_SHA256:
        raise ValueError("expected the original pinned Phosphor speech layer")
    verify_phosphor_layer(source)
    with tarfile.open(source, "r:") as original, tarfile.open(output, "x") as rebuilt:
        for member in original.getmembers():
            if member.name == "manifest.json":
                contents = preview_descriptor(cloned_default=True)
                member.size = len(contents)
                rebuilt.addfile(member, BytesIO(contents))
            elif member.name == f"speech/{DEFAULT_VOICE_FILE}":
                member.size = voice.stat().st_size
                with voice.open("rb") as stream:
                    rebuilt.addfile(member, stream)
            else:
                with original.extractfile(member) as stream:
                    rebuilt.addfile(member, stream)
    verify_phosphor_layer(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-store", required=True, type=Path)
    parser.add_argument("--voice", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("output store already exists")

    repository, tag = PHOSPHOR_TAG.rsplit(":", 1)
    relative_manifest = Path("manifests-v2") / "ollama.com" / repository / tag
    original_manifest = args.original_store / relative_manifest
    if file_sha256(original_manifest) != MANIFEST_SHA256:
        raise ValueError("the input store does not match the original Ollama release")
    manifest = json.loads(original_manifest.read_text(encoding="utf-8"))
    original_blobs = args.original_store / "blobs"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phosphor-voice-", dir=args.out.parent) as temporary:
        stage = Path(temporary)
        store = stage / "models"
        blobs = store / "blobs"
        blobs.mkdir(parents=True)
        for index, record in enumerate(manifest["layers"]):
            source = original_blobs / record["digest"].replace(":", "-", 1)
            if record["mediaType"] == PHOSPHOR_LAYER_TYPE:
                speech = stage / "speech.tar"
                repack_speech(source, args.voice, speech)
                manifest["layers"][index] = store_layer(blobs, PHOSPHOR_LAYER_TYPE, speech)
            else:
                stored = store_layer(blobs, record["mediaType"], source, record["digest"].split(":", 1)[1])
                if stored != record:
                    raise ValueError("unchanged layer failed integrity check")
        config = manifest["config"]
        original_config = original_blobs / config["digest"].replace(":", "-", 1)
        if store_layer(blobs, config["mediaType"], original_config, config["digest"].split(":", 1)[1]) != config:
            raise ValueError("unchanged config failed integrity check")
        path = store / relative_manifest
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        digest = file_sha256(path)
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        store.rename(args.out)
    print(json.dumps({"tag": PHOSPHOR_TAG, "manifest": str(args.out / relative_manifest), "sha256": digest}))


if __name__ == "__main__":
    main()
