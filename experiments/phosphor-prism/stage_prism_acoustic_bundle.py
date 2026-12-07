"""Materialize and verify a local Prism acoustic candidate from a sealed file plan."""

import argparse
import ast
from base64 import urlsafe_b64encode
import csv
import fcntl
import json
from pathlib import Path, PurePosixPath
import re
import shutil

from training_suite.models.sophon_bundle import _digest


PLAN_SCHEMA = "robit.phosphor-prism-acoustic-plan.v1"
BUNDLE_SCHEMA = "robit.phosphor-prism-acoustic-bundle.v1"
MANIFEST = "manifest.json"
SUMS = "SHA256SUMS"
SPEECH_NUMERIC = {"num2words": "0.5.14", "docopt": "0.6.2"}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def path_name(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or path.as_posix() != name
            or any(part.startswith(".") or not re.fullmatch(r"[\w.+~-]+", part, re.ASCII) for part in path.parts)
            or name in {MANIFEST, SUMS}):
        raise ValueError(f"invalid portable bundle path {name!r}")
    return path


def validate_entry(entry):
    if (type(entry["size"]) is not int or entry["size"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
        raise ValueError("invalid pinned bundle file")


def check(path, entry):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"] or _digest(path) != entry["sha256"]:
        raise ValueError(f"bundle asset does not match its digest or size: {path}")


def checksums(root, files):
    pins = {name: value["sha256"] for name, value in files.items()}
    pins[MANIFEST] = _digest(root / MANIFEST)
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(pins.items()))


def verify_dynamic_sources(root, files):
    profile_name = "profile.json"
    if profile_name not in files:
        return
    profile = json.loads((root / profile_name).read_text())
    model = path_name(profile["model"])
    pending = [model / "encoding_qwen4.py", model / "tokenization_qwen4.py"]
    if video := profile.get("prism_video"):
        pending.append(path_name(video["processor"]) / "processing_qwen4.py")
    seen = set()
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        if module.as_posix() not in files:
            raise ValueError(f"missing relative module in native tokenizer or processor: {module}")
        seen.add(module)
        code = ast.parse((root / module).read_bytes())
        for node in ast.walk(code):
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1 or node.module is None or "." in node.module:
                    raise ValueError(f"unexpected native source layout for relative import in {module}")
                pending.append(module.with_name(node.module + ".py"))


def verify(root, *, expected_manifest=None):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("use a local regular bundle directory")
    for name in (MANIFEST, SUMS):
        if (root / name).is_symlink() or not (root / name).is_file():
            raise ValueError(f"expected a regular {name} file")
    manifest = json.loads((root / MANIFEST).read_text())
    if manifest.get("schema") != BUNDLE_SCHEMA or manifest.get("qualification") != "local_experimental":
        raise ValueError("unexpected Phosphor Prism bundle manifest")
    actual_manifest = _digest(root / MANIFEST)
    if expected_manifest is not None and actual_manifest != expected_manifest:
        raise ValueError("unexpected manifest digest")
    files = manifest["files"]
    expected = {MANIFEST, SUMS} | files.keys()
    directories = {str(parent) for name in files for parent in path_name(name).parents} - {"."}
    actual = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError(f"nonportable bundle member {name}")
        if path.is_dir() and name not in directories:
            raise ValueError(f"unexpected bundle directory {name}")
        if path.is_file():
            actual.add(name)
    if actual != expected:
        raise ValueError("bundle file set differs from its manifest")
    if (root / SUMS).read_text() != checksums(root, files):
        raise ValueError("bundle checksum list differs from its manifest")
    verify_dynamic_sources(root, files)
    for name, value in files.items():
        validate_entry(value)
        check(root / name, value)
    return {"manifest_sha256": actual_manifest, "verified_files": len(files),
            "verified_bytes": sum(entry["size"] for entry in files.values())}


def speech_numeric_plan(overlay, expected_manifest, packages, output):
    overlay = overlay.absolute()
    verify(overlay, expected_manifest=expected_manifest)
    packages = packages.resolve(strict=True)
    previous = json.loads((overlay / MANIFEST).read_text())
    files = {name: dict(entry, source=str(overlay / name)) for name, entry in previous["files"].items()}
    for name, version in SPEECH_NUMERIC.items():
        metadata = f"{name}-{version}.dist-info"
        record = packages / metadata / "RECORD"
        with record.open(newline="", encoding="utf-8") as stream:
            for location, signature, size in csv.reader(stream):
                parts = PurePosixPath(location).parts
                if (not parts or parts[0] not in (metadata, name, f"{name}.py")
                        or location.endswith(".pyc")):
                    continue
                relative = path_name(location)
                source = packages / relative
                if source.resolve(strict=True) != source or not source.is_file():
                    raise ValueError(f"expected a regular installed dependency: {source}")
                digest, count = _digest(source), source.stat().st_size
                expected = "sha256=" + urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
                if relative.as_posix() != f"{metadata}/RECORD" and (signature != expected or size != str(count)):
                    raise ValueError(f"installed dependency differs from its RECORD: {source}")
                files[f"speech-numeric/{relative}"] = {"source": str(source), "size": count, "sha256": digest}
    for module in ("num2words/__init__.py", "docopt.py"):
        if f"speech-numeric/{module}" not in files:
            raise ValueError(f"installed dependency RECORD omits {module}")
    sources = dict(previous["sources"], prior_overlay_manifest_sha256=expected_manifest, speech_numeric=SPEECH_NUMERIC)
    write_json(output, {"schema": PLAN_SCHEMA, "sources": sources, "files": files})
    return {"plan_sha256": _digest(output), "planned_files": len(files)}


def stage(plan_file, output):
    plan = json.loads(plan_file.read_text())
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("unexpected Prism input plan")
    paths = {name: path_name(name) for name in plan["files"]}
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Use a plan-specific working directory so a resumed job cannot combine two builds.
    working = output.with_name(f".{output.name}.{_digest(plan_file)[:16]}.partial")
    lock_path = working.with_suffix(".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        working.mkdir(mode=0o700, exist_ok=True)
        if working.is_symlink():
            raise ValueError("the partial bundle must be a local directory")
        pending = working.with_suffix(".copy")
        if pending.is_symlink():
            raise ValueError("symlink at partial copy path")
        pending.unlink(missing_ok=True)
        portable = {}
        for name, entry in plan["files"].items():
            validate_entry(entry)
            source = Path(entry["source"]).resolve(strict=True)
            dest = working / paths[name]
            if any(parent.is_symlink() for parent in dest.parents if parent.is_relative_to(working)):
                raise ValueError("symlink in partial staging path")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, pending)
                check(pending, entry)
                pending.rename(dest)
            else:
                check(dest, entry)
            portable[name] = {key: entry[key] for key in ("size", "sha256")}
            print(f"Verified {name}", flush=True)
        manifest = {"schema": BUNDLE_SCHEMA, "qualification": "local_experimental",
                    "sources": plan["sources"], "files": portable}
        if not (working / MANIFEST).exists():
            write_json(pending, manifest)
            pending.rename(working / MANIFEST)
        elif json.loads((working / MANIFEST).read_text()) != manifest:
            raise ValueError("partial bundle manifest differs from the current plan")
        if not (working / SUMS).exists():
            with pending.open("x", encoding="utf-8") as stream:
                stream.write(checksums(working, portable))
            pending.rename(working / SUMS)
        result = verify(working)
        working.rename(output)
        return result


def local_profile(root, token_file, output):
    """Write an operator-owned profile pointing to the sealed assets and local Portal."""
    from training_suite.sophon_native_server import read_profile

    root = root.resolve(strict=True)
    if output.resolve().is_relative_to(root):
        raise ValueError("write the runtime profile outside the sealed bundle")
    manifest = json.loads((root / MANIFEST).read_text())
    template = root / "profile.json"
    check(template, manifest["files"][template.name])
    profile = json.loads(template.read_text())

    def resolve(fields, record):
        for name in fields:
            if name in record:
                path = root / path_name(record[name])
                absolute = path.resolve(strict=True)
                if not absolute.is_relative_to(root) or path != absolute:
                    raise ValueError(f"nonportable profile member {record[name]!r}")
                record[name] = str(absolute)

    resolve(("model", "donor_config", "connector", "donor_projector"), profile)
    resolve(("processor", "projector", "layerwise_projector"), profile.get("prism_video", {}))
    resolve(("path",), profile["qwen4"].get("adapter", {}))
    profile["phosphor_harness"]["token_file"] = str(token_file.resolve(strict=True))
    write_json(output, profile)
    try:
        read_profile(output)
    except Exception:
        output.unlink()
        raise
    return {"profile": str(output.resolve()), "sha256": _digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    materialize = commands.add_parser("stage")
    materialize.add_argument("plan", type=Path)
    materialize.add_argument("output", type=Path)
    validate = commands.add_parser("verify")
    validate.add_argument("output", type=Path)
    validate.add_argument("--manifest-sha256")
    numeric = commands.add_parser("speech-numeric-plan")
    numeric.add_argument("overlay", type=Path)
    numeric.add_argument("packages", type=Path, help="installed num2words and docopt package directory")
    numeric.add_argument("output", type=Path)
    numeric.add_argument("--manifest-sha256", required=True)
    materialize_profile = commands.add_parser("profile")
    materialize_profile.add_argument("bundle", type=Path)
    materialize_profile.add_argument("portal_token", type=Path)
    materialize_profile.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.plan, args.output)
    elif args.command == "verify":
        result = verify(args.output, expected_manifest=args.manifest_sha256)
    elif args.command == "speech-numeric-plan":
        result = speech_numeric_plan(args.overlay, args.manifest_sha256, args.packages, args.output)
    else:
        result = local_profile(args.bundle, args.portal_token, args.output)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
