"""Stage an IQ3_XS experiment store while referencing the original immutable blobs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


STOCK_SHA256 = "38220de801d99ae163c8709387f60d2595c4cc184871c3523a9cb6bb2c9595ef"
SOURCE = Path("manifests-v2/ollama.com/robit/inkling-2-mini/iq3-xs")


def link(source, destination):
    source = source.resolve(strict=True)
    if destination.is_symlink() and destination.resolve() == source:
        return
    destination.symlink_to(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_store", type=Path)
    parser.add_argument("test_store", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--tag", default="deep-coda")
    args = parser.parse_args()
    if args.source_store.resolve() == args.test_store.resolve():
        raise ValueError("use an isolated model store")
    if not args.tag.replace("-", "").isalnum() or args.tag == "iq3-xs":
        raise ValueError("invalid tag for an isolated adapter")
    raw = (args.source_store / SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != STOCK_SHA256:
        raise ValueError("the source manifest differs from the frozen benchmark backing")
    data = json.loads(raw)
    test = args.test_store / SOURCE
    test.parent.mkdir(parents=True, exist_ok=True)
    blobdir = args.test_store / "blobs"
    blobdir.mkdir(exist_ok=True)
    for item in [data["config"], *data["layers"]]:
        name = item["digest"].replace(":", "-")
        source = args.source_store / "blobs" / name
        if source.stat().st_size != item["size"]:
            raise ValueError(f"size mismatch for {name}")
        link(source, blobdir / name)
    if test.exists():
        if test.read_bytes() != raw:
            raise ValueError("isolated baseline tag already has a different manifest")
    else:
        with test.open("xb") as file:
            file.write(raw)

    with args.adapter.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    name = blobdir / ("sha256-" + sha)
    if not name.exists():
        with name.open("xb") as file, args.adapter.open("rb") as original:
            shutil.copyfileobj(original, file)
    data["layers"].append({"mediaType": "application/vnd.ollama.image.adapter", "digest": f"sha256:{sha}",
                           "size": args.adapter.stat().st_size, "from": args.adapter.name})
    adapted = test.with_name(args.tag)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    with adapted.open("xb") as file:
        file.write(payload)
    print(json.dumps({"tag": f"robit/inkling-2-mini:{args.tag}", "adapter_sha256": sha,
                      "stock_manifest_sha256": STOCK_SHA256, "manifest_sha256": hashlib.sha256(payload).hexdigest()}))


if __name__ == "__main__":
    main()
