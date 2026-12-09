"""Create a digest-verified GGUF target, vision projector and draft request for Ollama."""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import re
import shutil

from stage_qwen4_ollama import OLLAMA_VERSION, sha256


REPOSITORY = "manitcor/Qwen4-35B-A3B-OBLITERATED-MTP-experimental"
REVISION = "0e5dcdbe8580d75401f24b86a53bfb00b83dc164"
STOCK_DRAFT_REVISION = "06c1bf24df22f0045948928730f4ac8169a81f30"
STOCK_DRAFT_DIGEST = "1b19d16f048237abee1ba38b325cb1d55319342fbcbfe70fa49ac85d5939ec6c"
DRAFT = "mtp-Qwen4-35B-A3B-BF16.gguf"
SHARDS = tuple(f"Qwen4-35B-A3B-OBLITERATED-Q4_K_M-{index:05d}-of-00003.gguf" for index in range(1, 4))
CAPABILITIES = ["completion", "vision", "tools", "thinking"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def checked_blob(path, digest, size):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or path.stat().st_size != size or sha256(path) != digest[7:]:
        raise ValueError(f"weight or metadata payload did not match the pinned size and digest: {path}")
    return digest


def copy_blob(path, digest, blobs):
    target = blobs / digest.replace(":", "-")
    try:
        os.link(path.resolve(strict=True), target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(path, target)


def stage(args):
    source = read(args.hub_manifest)
    if source.get("id") != REPOSITORY or source.get("sha") != REVISION:
        raise ValueError("unexpected Hugging Face checkpoint revision")
    lfs = {row["rfilename"]: row["lfs"] for row in source["siblings"] if "lfs" in row}
    if lfs[DRAFT]["sha256"] != STOCK_DRAFT_DIGEST:
        raise ValueError("the provided draft is different from the pinned upstream BF16 draft")
    target_names = SHARDS if args.target == "split" else ()
    downloads = {}
    for name in (*target_names, DRAFT):
        downloads[name] = checked_blob(args.source / name, "sha256:" + lfs[name]["sha256"], lfs[name]["size"])

    previous = read(args.previous_manifest)
    typed = {item["mediaType"].rsplit(".", 1)[-1]: item for item in previous["layers"]}
    expected = {"projector", "model", "system", "license", "params"}
    if set(typed) != expected or len(previous["layers"]) != len(expected):
        raise ValueError("prior stock package did not have the known model, projector, and runtime instructions")

    def check_previous(item):
        digest = item["digest"]
        path = args.previous_blobs / digest.replace(":", "-")
        checked_blob(path, digest, item["size"])
        return path

    config = read(check_previous(previous["config"]))
    if ((config.get("renderer"), config.get("parser"), config.get("requires")) != ("qwen4", "qwen4", OLLAMA_VERSION)
            or config.get("model_family") != "qwen4exp" or config.get("capabilities") != CAPABILITIES):
        raise ValueError("the previous package is not the qualified native Qwen4 capability profile")
    parts = {key: check_previous(typed[key]) for key in sorted(expected - {"model"})}
    if not target_names:
        parts["model"] = check_previous(typed["model"])

    args.output.mkdir(mode=0o700, parents=True)
    blobs = args.output / "model-store/blobs"
    blobs.mkdir(parents=True)
    files = {"mmproj-f32.gguf": typed["projector"]["digest"]}
    copy_blob(parts["projector"], files["mmproj-f32.gguf"], blobs)
    for name, digest in downloads.items():
        copy_blob(args.source / name, digest, blobs)
        if name != DRAFT:
            files[name] = digest
    if not target_names:
        files["qwen4-obliterated-Q4_K_M.gguf"] = typed["model"]["digest"]
        copy_blob(parts["model"], typed["model"]["digest"], blobs)

    parameters = read(parts["params"])
    parameters["draft_num_predict"] = 3
    attribution = (f"\nStock BF16 MTP draft from ggml-org/Qwen4-35B-A3B-GGUF@{STOCK_DRAFT_REVISION}, "
                   f"paired in {REPOSITORY}@{REVISION} (Apache-2.0).\n")
    if target_names:
        attribution += ("Q4_K_M split target from OBLITERATUS/Qwen4-35B-A3B-OBLITERATED-GGUF"
                        "@3a17b19e4d9a68de131b33bb14e1fda44ec41a34.\n")
    create = {"model": "robit/qwen4-35b-a3b-obliterated:mtp-candidate", "stream": False, "files": files,
              "draft_files": {DRAFT: downloads[DRAFT]}, "system": parts["system"].read_text(encoding="utf-8"),
              "license": parts["license"].read_text(encoding="utf-8") + attribution,
              "parameters": parameters, "renderer": "qwen4", "parser": "qwen4", "requires": OLLAMA_VERSION,
              "capabilities": CAPABILITIES}
    save(args.output / "create.json", create)
    save(args.output / "input-lineage.json", {"repository": REPOSITORY, "revision": REVISION,
         "hf_manifest_sha256": sha256(args.hub_manifest), "original_manifest_sha256": sha256(args.previous_manifest),
         "target_selection": args.target, "native_blobs": files, "draft_blobs": create["draft_files"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "hub-manifest", "previous-manifest", "previous-blobs", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--target", choices=("current", "split"), required=True)
    stage(cli.parse_args())


if __name__ == "__main__":
    main()
