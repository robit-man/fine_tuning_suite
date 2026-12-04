"""Stage and verify the experimental Qwen 4B and frozen Sophon native bundle."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

from training_suite.models.sophon_bundle import _digest, _speech_name
from training_suite.models.sophon_components import SCHEMA as SOURCE_SCHEMA
from training_suite.models.sophon_components import SPEECH_FILES, extract_speech_assets
from training_suite.sophon_native_server import PROFILE_SCHEMA, read_profile

SCHEMA = "robit.sophon-omni-native-qwen4b-bundle.v1"
LOCK_SCHEMA = "robit.sophon-omni-native-qwen4b-lock.v1"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DONOR = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
SOPHON = "adventists-ai/Sophon-Realtime-4B-E2E"
DONOR_RUNTIME = "QwenLM/Qwen3-Omni"
SPEECH_RUNTIME = "adventists-ai/sophon-realtime"
SHARDS = frozenset(f"model-{part:05d}-of-00003.safetensors" for part in range(1, 4))
QWEN_FILES = SHARDS | {
    "LICENSE", "README.md", "config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json",
}
GENERATION_CONFIG = "qwen/generation_config.json"
GENERATION_CONFIG_NAME = "generation_config.json"
# SOURCE_MANIFEST lacks this small file from the pinned snapshot. It supplies the
# second EOS token and pad token used by the measured checkpoint at inference.
GENERATION_CONFIG_PIN = {"sha256": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48", "size": 238}
GENERATION_CONFIG_GIT_BLOB = "432531a002c181a19de338313d2375e9d7494d7e"
DONOR_FILES = {"config.json", "preprocessor_config.json"}
PROJECTOR = "acoustic/comprehension-projector.gguf"
CONNECTOR = "connector/bridge.safetensors"
CONNECTOR_CONFIG = "connector/bridge_config.json"
CONNECTOR_SHA256 = "d7521872c82db350bc8b0079ce6118d8a97f1d1142839fa3ca85658f904fce9d"
CONNECTOR_CONFIG_SHA256 = "0b697c885e817f6138269fe72e64aa61fee34fe6da4f4c4e4258d13859f021f5"
MIDPOINT_SHA256 = "86d72ef55f8459e5e8b84dcc5b5b8a52ffe62df93932de176e49c74297b058d3"
MIDPOINT_CONFIG_SHA256 = "399190a55f64b31aad00b7ed9d77a4c19096fbaa76ff8479dc5f3b3ff3b6990a"
MIDPOINT_SELECTION_SHA256 = "588ff7aced853ab02fed3f23a406500cfd5d30117f548bcf132bcafc74563d08"
PROFILE = "profile.json"
SOURCE_LOCK = "sources.lock.json"
MANIFEST = "manifest.json"
SUMS = "SHA256SUMS"
FILES = (
    {f"qwen/{name}" for name in QWEN_FILES}
    | {f"donor/{name}" for name in DONOR_FILES}
    | {_speech_name(name) for name in SPEECH_FILES}
    | {GENERATION_CONFIG, PROJECTOR, CONNECTOR, CONNECTOR_CONFIG, PROFILE, SOURCE_LOCK}
)
PORTABLE_PROFILE = {
    "schema": PROFILE_SCHEMA, "model": "qwen", "donor_config": "donor",
    "donor_projector": PROJECTOR, "connector": "connector",
    "system_prompt": "Listen to the supplied audio and answer the user clearly.",
    "speech_worker_url": "ws://127.0.0.1:8120/tts", "language": "en", "max_new_tokens": 160,
}


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _check_sha(value: str, length: int) -> None:
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
        raise ValueError(f"expected a full {length}-digit revision or digest")


def _entry(path: Path, sha: str | None = None) -> dict:
    return {"sha256": sha if sha is not None else _digest(path), "size": path.stat().st_size}


def _verify_entry(path: Path, entry: dict) -> None:
    if not isinstance(entry, dict) or entry.keys() != {"sha256", "size"}:
        raise ValueError(f"invalid manifest entry for {path.name}")
    _check_sha(entry["sha256"], 64)
    if type(entry["size"]) is not int or entry["size"] <= 0:
        raise ValueError(f"invalid manifest size for {path.name}")
    if path.stat().st_size != entry["size"] or _digest(path) != entry["sha256"]:
        raise ValueError(f"bundle digest or size mismatch: {path.name}")


def _checksums(files: dict, manifest_sha: str) -> str:
    digests = {name: entry["sha256"] for name, entry in files.items()} | {MANIFEST: manifest_sha}
    return "".join(f"{sha}  {name}\n" for name, sha in sorted(digests.items()))


def _connector_pin(variant: str) -> dict:
    shared = {"architecture": "qwen3a-final-projector", "redistribution": "unreviewed"}
    if variant == "continuation":
        return {**shared, "updates": 5000, "sha256": CONNECTOR_SHA256, "config_sha256": CONNECTOR_CONFIG_SHA256}
    if variant == "midpoint":
        return {**shared, "variant": variant, "continuation_fraction": "0.5", "sha256": MIDPOINT_SHA256,
                "config_sha256": MIDPOINT_CONFIG_SHA256, "selection_sha256": MIDPOINT_SELECTION_SHA256}
    raise ValueError("unknown pinned native connector variant")


def verify_bundle(root: Path, *, expected_manifest_sha256: str | None = None) -> dict:
    """Recheck the sorted inventory and profile without reading any upstream cache."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("native bundle must be a portable directory")
    expected_files = FILES | {MANIFEST, SUMS}
    expected_dirs = {parent.as_posix() for name in expected_files for parent in Path(name).parents} - {"."}
    present = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError(f"bundle component must be a portable regular file or directory: {name}")
        expected = expected_dirs if path.is_dir() else expected_files
        if name not in expected:
            raise ValueError(f"unexpected native bundle path: {name}")
        present.add(name)
    if present != expected_files | expected_dirs:
        raise ValueError("native bundle directory has missing files")

    manifest_sha = _digest(root / MANIFEST)
    if expected_manifest_sha256 is not None:
        _check_sha(expected_manifest_sha256, 64)
        if manifest_sha != expected_manifest_sha256:
            raise ValueError("native bundle manifest SHA-256 mismatch")
    manifest = _load_json(root / MANIFEST)
    if (manifest.get("schema") != SCHEMA or manifest.get("qualification") != "experimental"
            or manifest.get("publication") != "local-only"):
        raise ValueError("invalid native bundle manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or files.keys() != FILES or list(files) != sorted(FILES):
        raise ValueError("native bundle manifest requires the exact sorted component inventory")
    for name in sorted(FILES):
        _verify_entry(root / name, files[name])
    if (root / SUMS).read_text(encoding="utf-8") != _checksums(files, manifest_sha):
        raise ValueError("native bundle SHA256SUMS does not match its manifest")
    if files[GENERATION_CONFIG] != GENERATION_CONFIG_PIN:
        raise ValueError("native bundle does not contain the pinned generation configuration")
    if _load_json(root / PROFILE) != PORTABLE_PROFILE:
        raise ValueError("invalid portable native profile")
    read_profile(root / PROFILE)
    lock = _load_json(root / SOURCE_LOCK)
    if lock.get("schema") != LOCK_SCHEMA:
        raise ValueError("invalid native bundle source lock")
    _check_sha(lock["suite_revision"], 40)
    _check_sha(lock["source_manifest_sha256"], 64)
    pin = _connector_pin(lock["connector"].get("variant", "continuation"))
    if (lock["language_model"]["repository"] != QWEN or lock["audio_donor"]["repository"] != DONOR
            or lock["speech_worker"]["repository"] != SOPHON
            or lock["language_model"]["generation_config"]["sha256"] != GENERATION_CONFIG_PIN["sha256"]
            or lock["audio_donor"]["projector_sha256"] != files[PROJECTOR]["sha256"]
            or any(lock["connector"].get(key) != value for key, value in pin.items())
            or files[CONNECTOR]["sha256"] != pin["sha256"] or files[CONNECTOR_CONFIG]["sha256"] != pin["config_sha256"]):
        raise ValueError("native source lock does not match the verified assets")
    _check_pairing(root / "qwen", root / "connector", lock, files)
    return {**manifest, "manifest_sha256": manifest_sha, "verified_bytes": sum(e["size"] for e in files.values())}


def _source_pins(evidence: dict, source_sha: str, suite_revision: str, connector_pin: dict) -> tuple[dict, dict]:
    if evidence.get("schema") != SOURCE_SCHEMA:
        raise ValueError("invalid Sophon source manifest schema")
    hub = evidence["hub"]
    qwen, donor, speech = hub[QWEN], hub[DONOR], hub[SOPHON]
    standalone = evidence["standalone_speech"]
    runtime = evidence["local_runtime"]
    feature = runtime["qwen4b_pilot_feature_extractor"]
    projector_sha = feature["audio_projector_sha256"]
    qwen_inventory = qwen["sha256_inventory"]
    if (qwen_inventory.keys() - {GENERATION_CONFIG_NAME} != QWEN_FILES
            or qwen_inventory.get(GENERATION_CONFIG_NAME, GENERATION_CONFIG_PIN) != GENERATION_CONFIG_PIN
            or standalone["files"].keys() != SPEECH_FILES
            or standalone["repository"] != SOPHON or standalone["revision"] != speech["revision"]
            or standalone["runtime_sha"] != evidence["git"][SPEECH_RUNTIME]
            or donor["sha256_inventory"]["config.json"]["sha256"] != feature["donor_config_sha256"]
            or projector_sha != runtime["qwen4b_ridge_alignment_sources"]["source_audio_projector_sha256"]):
        raise ValueError("native bundle source pins disagree")
    for revision in (qwen["revision"], donor["revision"], speech["revision"],
                     evidence["git"][SPEECH_RUNTIME], evidence["git"][DONOR_RUNTIME]):
        _check_sha(revision, 40)
    _check_sha(projector_sha, 64)
    lock = {
        "schema": LOCK_SCHEMA, "suite_revision": suite_revision, "source_manifest_sha256": source_sha,
        "language_model": {
            "repository": QWEN, "revision": qwen["revision"], "license": qwen["license"],
            "format": "original safetensors", "generation_config": {
                **GENERATION_CONFIG_PIN, "git_blob_sha1": GENERATION_CONFIG_GIT_BLOB,
            },
        },
        "audio_donor": {"repository": DONOR, "revision": donor["revision"], "license": donor["license"],
                        "projector_sha256": projector_sha, "projector_layout": "original combined audio/vision GGUF",
                        "loaded_view": "audio", "runtime_repository": DONOR_RUNTIME,
                        "runtime_revision": evidence["git"][DONOR_RUNTIME]},
        "connector": connector_pin,
        "speech_worker": {"repository": SOPHON, "revision": speech["revision"], "license": speech["license"],
                          "runtime_repository": SPEECH_RUNTIME, "runtime_revision": standalone["runtime_sha"],
                          "environment": runtime["sophon_standalone"]},
        "native_environment": {
            "python": "3.12.3", "torch": feature["torch"], "transformers": feature["transformers"],
            "accelerate": "1.13.0", "safetensors": "0.8.0rc0", "numpy": "2.5.3", "gguf": "0.19.0",
            "ml-dtypes": "0.6.0", "scipy": "1.18.1", "soundfile": "0.14.0", "websockets": "15.0.1",
            "num2words": "0.5.14", "flask": "3.0.2", **runtime["native_tool_validation"],
        },
    }
    files = {f"qwen/{name}": qwen_inventory[name] for name in QWEN_FILES}
    files[GENERATION_CONFIG] = GENERATION_CONFIG_PIN
    files.update({f"donor/{name}": donor["sha256_inventory"][name] for name in DONOR_FILES})
    files.update({_speech_name(name): entry for name, entry in standalone["files"].items()})
    return lock, files


def _check_pairing(qwen: Path, connector_dir: Path, lock: dict, files: dict) -> None:
    config = _load_json(qwen / "config.json")
    index = _load_json(qwen / "model.safetensors.index.json")["weight_map"]
    if (config.get("model_type") != "qwen3" or config.get("hidden_size") != 2560
            or not isinstance(index, dict) or set(index.values()) != SHARDS):
        raise ValueError("Qwen bundle requires its original 4B configuration and three shards")
    connector = _load_json(connector_dir / "bridge_config.json")
    bridge = connector["bridge"]
    lineage = connector["manifest"]
    pin = lock["connector"]
    if pin.get("variant") == "midpoint":
        provenance = lineage["abi"]
        if (lineage["continuation_fraction"] != pin["continuation_fraction"]
                or lineage["continuation"]["weights_sha256"] != CONNECTOR_SHA256
                or lineage["continuation"]["initial_connector"] != lineage["parent"]["weights_sha256"]):
            raise ValueError("measured connector midpoint lineage is inconsistent")
    else:
        training = lineage["training"]
        provenance = training["provenance"]
        if [step["step"] for step in training["steps"]] != list(range(1, 5001)):
            raise ValueError("measured connector training sequence is incomplete")
    revision = lock["language_model"]["revision"]
    if (connector["frozen_model_weights_included"] is not False
            or bridge["architecture"] != "qwen3a-final-projector"
            or (bridge["source_width"], bridge["target_width"]) != (1280, 2560)
            or lineage["base_revision"] != revision or provenance["model_revision"] != revision
            or provenance["model_config_sha256"] != files["qwen/config.json"]["sha256"]
            or provenance["donor_config_sha256"] != files["donor/config.json"]["sha256"]
            or provenance["audio_projector_sha256"] != files[PROJECTOR]["sha256"]):
        raise ValueError("measured connector does not match the selected Qwen model and audio donor")


def stage_bundle(
    *, snapshot: Path, source_manifest: Path, qwen_snapshot: Path, donor_config: Path,
    donor_projector: Path, connector: Path, suite_revision: str, output: Path, connector_variant: str = "continuation",
) -> dict:
    """Materialize and verify the pinned assets before exposing the new directory."""
    _check_sha(suite_revision, 40)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    pin = _connector_pin(connector_variant)
    lock, files = _source_pins(_load_json(source_manifest), _digest(source_manifest), suite_revision, pin)
    inputs = {f"qwen/{name}": qwen_snapshot / name for name in QWEN_FILES}
    inputs[GENERATION_CONFIG] = qwen_snapshot / GENERATION_CONFIG_NAME
    inputs.update({f"donor/{name}": donor_config / name for name in DONOR_FILES})
    inputs.update({PROJECTOR: donor_projector, CONNECTOR: connector / "bridge.safetensors",
                   CONNECTOR_CONFIG: connector / "bridge_config.json"})
    files.update({PROJECTOR: _entry(donor_projector, lock["audio_donor"]["projector_sha256"]),
                  CONNECTOR: _entry(inputs[CONNECTOR], pin["sha256"]),
                  CONNECTOR_CONFIG: _entry(inputs[CONNECTOR_CONFIG], pin["config_sha256"])})
    _check_pairing(qwen_snapshot, connector, lock, files)

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        for name, source in sorted(inputs.items()):
            target = bundle / name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        extract_speech_assets(snapshot, source_manifest, bundle / "speech", materialize=True)
        (bundle / "speech/extraction.json").unlink()
        _write_json(bundle / PROFILE, PORTABLE_PROFILE)
        _write_json(bundle / SOURCE_LOCK, lock)
        for name in (PROFILE, SOURCE_LOCK):
            files[name] = _entry(bundle / name)
        manifest = {"schema": SCHEMA, "qualification": "experimental", "publication": "local-only", "files": files}
        _write_json(bundle / MANIFEST, manifest)
        manifest_sha = _digest(bundle / MANIFEST)
        (bundle / SUMS).write_text(_checksums(files, manifest_sha), encoding="utf-8")
        verified = verify_bundle(bundle, expected_manifest_sha256=manifest_sha)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        bundle.rename(output)
    return verified


def add_commands(sub) -> None:
    stage = sub.add_parser("sophon-stage-native-bundle", help="Stage the pinned experimental Qwen and Sophon bundle")
    for name in ("snapshot", "manifest", "qwen-snapshot", "donor-config", "donor-projector", "connector", "out"):
        stage.add_argument(f"--{name}", type=Path, required=True)
    stage.add_argument("--suite-revision", required=True)
    stage.add_argument("--connector-variant", choices=("continuation", "midpoint"), default="continuation")
    stage.set_defaults(func=_stage_cli)
    verify = sub.add_parser("sophon-verify-native-bundle", help="Independently verify a staged native bundle")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--expected-manifest-sha256")
    verify.set_defaults(func=_verify_cli)


def _stage_cli(args: argparse.Namespace) -> None:
    try:
        result = stage_bundle(
            snapshot=args.snapshot, source_manifest=args.manifest, qwen_snapshot=args.qwen_snapshot,
            donor_config=args.donor_config, donor_projector=args.donor_projector, connector=args.connector,
            suite_revision=args.suite_revision, output=args.out, connector_variant=args.connector_variant,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Sophon native bundle staging failed: {exc}") from exc
    print(json.dumps(result, indent=2))


def _verify_cli(args: argparse.Namespace) -> None:
    try:
        result = verify_bundle(args.directory, expected_manifest_sha256=args.expected_manifest_sha256)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Sophon native bundle verification failed: {exc}") from exc
    print(json.dumps(result, indent=2))
