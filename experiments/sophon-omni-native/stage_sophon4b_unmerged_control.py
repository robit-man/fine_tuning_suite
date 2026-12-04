"""Stage a local 4B duplex control that changes only the expressive language merge."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("sophon", "base", "base-index", "audit", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("control directory already exists")
    thinker = args.sophon / "thinker"
    adapted_index = thinker / "model.safetensors.index.json"
    audit = json.loads(args.audit.read_text())
    base_map = json.loads(args.base_index.read_text())["weight_map"]
    merged_map = json.loads(adapted_index.read_text())["weight_map"]
    base_files = sorted(set(base_map.values()))
    if not base_files or any(Path(name).name != name or not name.endswith(".safetensors") for name in base_files):
        raise ValueError("unexpected 4B source shard filenames")
    groups = audit["tensor_counts_by_prefix"]
    if (
        audit["base_index_sha256"] != digest(args.base_index)
        or audit["adapted_index_sha256"] != digest(adapted_index)
        or base_map.keys() != merged_map.keys()
        or any(stat.get("shape_or_dtype_mismatch") or stat.get("shard_unavailable") for stat in groups.values())
        or any(set(counts) != {"byte_identical"} for name, counts in groups.items() if name != "language_model")
        or not groups["language_model"].get("changed")
    ):
        raise ValueError("expected the complete verified same-architecture 4B language-only comparison")

    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as temp:
        root = Path(temp) / "control"
        (root / "thinker").mkdir(mode=0o700, parents=True)
        for source in args.sophon.iterdir():
            if source.name != "thinker" and not source.name.startswith("."):
                (root / source.name).symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())
        for source in thinker.iterdir():
            if source.suffix != ".safetensors" and source.name != adapted_index.name:
                (root / "thinker" / source.name).symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())
        for filename in base_files:
            source = (args.base / filename).resolve(strict=True)
            (root / "thinker" / filename).symlink_to(source)
        shutil.copyfile(args.base_index, root / "thinker/model.safetensors.index.json")
        receipt = {
            "schema": "robit.sophon-4b-unmerged-control.v1",
            "qualification": "pending_native_tool_replay",
            "base_index_sha256": audit["base_index_sha256"],
            "adapted_index_sha256": audit["adapted_index_sha256"],
            "comparison_sha256": digest(args.audit),
            "base_shards": base_files,
        }
        (root / "CONTROL.json").write_text(json.dumps(receipt, indent=2) + "\n")
        root.rename(args.out)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
