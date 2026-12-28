"""Prepare and publish the exact experimental duplex bundles from verified inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from reproduce_duplex import HERE, LOCK, PRISM, digest, verify

VOICE = "phosphor-voice"
NINE = "Phosphor"
NAMES = (VOICE, PRISM, NINE)
RUNTIME = "phosphor-harness@0.4.131"
DESCRIPTOR = "duplex-graft.json"
SCHEMA = "phosphor.duplex-graft.v1"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def card(name, original, source):
    title, rest = original.split("\n# ", 1)
    guide = f"[Full grafting guide](GRAFTING.md) · [Deployment and verification](DUPLEX_RELEASE.md) · [Weight and evaluation pins](DUPLEX_GRAFT_LOCK.json) · [Source](https://github.com/robit-man/fine_tuning_suite/tree/{source}/experiments/phosphor-prism)"
    if name == VOICE:
        return original.rstrip() + f"""

## Speech synthesis for the experimental duplex grafts

The 9B and 35B experiments changed the acoustic interface to the Thinker. They used the same December 17 E2 weights identified above. The two complete bundles supply the original Sophon Talker, HiFT, voice embedding, runtime configuration and separate input-side speech tower. The standalone download supplies the acoustic decoder and configuration. Use the hashes in the lock to select the matching speech stack.

The original 4B teacher provided archived turn probabilities during training. Each target Thinker now answers the four-option turn question and produces responses itself. The harness can prepare a private first speech block while the turn decision is pending. It fences playback and tool calls on the accepted generation. The 280 exact PCM and mel comparisons refer to the original acoustic checkpoint. The timing table in the guide measures the complete replay paths.

{guide}
"""
    header, rest = rest.split("\n", 1)
    parent = LOCK["parents"][name]
    if name == NINE:
        rest = rest[rest.index("## Quickstart"):]
        rest = rest.replace(" --revision v0.3.3", "")
        rest = rest.replace("## Tools and vision", "## Historical tool and device evaluations\n\nThe following results belong to earlier releases.\n\n### Tools and vision")
        overview = """The selected checkpoint trains the acoustic projector on native turn decisions, speech, tool calls and media tasks. The frozen Ornith 9B Q4_K_M decoder consumes 4,096-wide audio embeddings and answers the original Sophon turn question using the same weights as its response stream. The exported GGUF combines target vision, Omni audio and the selected two-layer projector. The included training tensors reproduce that export.

Step 90 of 120 selected 6,886,656 projector parameters. The A100 replay used two inference slots, private speech preparation and a 200 ms playback prebuffer. The median last-voice-to-monitor delay fell from 10.275 s to 2.232 s. Fifteen of 18 trials reached the monitor within three seconds. One premature turn, a 40 s outlier and 23 early releases over 277 annotated pauses remain important failure cases."""
    else:
        rest = rest[rest.index("## Download and use"):]
        rest = rest.replace("tree/phosphor-prism/", f"tree/{source}/")
        rest = rest.replace("The workstation used separate A100 80 GB PCIe devices for the native backplane and the Talker.",
                            "The matched replay ran the decoder and Talker on one A100 with a 75,000 MiB scope.")
        overview = """The selected checkpoint jointly trains a 1,280 to 2,048 audio connector and four attention output adapters on the frozen Qwen4 35B MoE. Step 120 selected 2,623,488 connector and 393,216 attention parameters. The default profile binds the new pair and enables direct, incremental speech. The target model owns the turn decision and reply. Use the original Sophon Talker and pinned E2 weights for synthesis.

On the matched A100 replay, resident expert banks 29 through 39 used group-128 INT8. The other banks used BF16. Median last-voice-to-monitor delay fell from 52.445 s to 3.716 s. Eight of 18 registrations reached playback within three seconds. The first decoder token preceded commit in 17 valid cases. Only two public text events preceded commit.

The former DPO and expression adapters require the parent connector. The alternative expression profile uses the archived parent connector. The default profile retains host placement for smaller workstation budgets. Apply the resident plan in the guide for the measured configuration."""
    return f"""{title}
# {header}

## Experimental duplex graft

{overview}

These are complete-path timings on paced recordings through a virtual speaker monitor. No accepted PCM was confirmed ready by the last voiced frame. The physical playback, interruption and capability gates remain open. For the earlier configuration use the [parent revision](https://huggingface.co/cudabenchmarktest/{name}/tree/{parent}).

{guide}

{rest.lstrip()}"""


def model_document(file, source):
    """Keep local Markdown links valid when the guide is copied to a model repository."""
    import re

    text = (HERE / file).read_text()
    def link(match):
        path = match[1]
        if path in {"DUPLEX_GRAFT_LOCK.json", "DUPLEX_RELEASE.md"}:
            return f"]({path})"
        if path == "DUPLEX_GRAFT_GUIDE.md":
            return "](GRAFTING.md)"
        target = (HERE / path).resolve().relative_to(HERE.parents[1])
        return f"](https://github.com/robit-man/fine_tuning_suite/blob/{source}/{target})"

    return re.sub(r"\]\((?!https?://)([^)]+)\)", link, text)


def stage(name, args, source):
    base = args.base / name
    root = args.output / name
    root.mkdir(parents=True)
    if (base / "revision").read_text() != LOCK["parents"][name]:
        raise ValueError(f"Unregistered parent for {name}")
    sizes = json.loads((base / "sizes.json").read_text())
    checksums = {path: sha for sha, path in (line.split("  ", 1) for line in
                 (base / "SHA256SUMS").read_text().splitlines())}
    for path, (size, sha) in sizes.items():
        if sha and checksums.get(path) != sha:
            raise ValueError(f"Parent checksum mismatch for {name}/{path}")
    for path in ("README.md", "manifest.json", "profile.json", "profile-expression.json", "checkpoint.json"):
        if path in checksums:
            verify(base / path, checksums[path])
    for path, source_file in (("GRAFTING.md", "DUPLEX_GRAFT_GUIDE.md"),
                              ("DUPLEX_GRAFT_LOCK.json", "DUPLEX_GRAFT_LOCK.json"),
                              ("DUPLEX_RELEASE.md", "DUPLEX_RELEASE.md")):
        if source_file.endswith(".md"):
            (root / path).write_text(model_document(source_file, source))
        else:
            shutil.copyfile(HERE / source_file, root / path)
    (root / "README.md").write_text(card(name, (base / "README.md").read_text(), source))
    if name == VOICE:
        for path in ("model.safetensors", "config.json"):
            verify(args.voice / path, LOCK["speech"]["speech/e2/" + path])
        write(root / DESCRIPTOR, {"schema": SCHEMA, "role": "native E2 synthesis",
                                  "source": source, "checkpoint": "checkpoint.json",
                                  "files": {path: checksums[path] for path in ("model.safetensors", "config.json")}})
    else:
        publish_model(name, args, base, root, source, checksums)
    for file in root.rglob("*"):
        if file.is_file():
            checksums[file.relative_to(root).as_posix()] = digest(file)
    (root / "SHA256SUMS").write_text("".join(f"{sha}  {path}\n" for path, sha in sorted(checksums.items())))
    print("Prepared", name, flush=True)


def publish_model(name, args, base, root, source, checksums):
    model = LOCK[name]
    bundle = args.phosphor if name == NINE else args.prism
    manifest = json.loads((base / "manifest.json").read_text())
    entries = manifest["weights" if name == NINE else "files"]
    length = "size_bytes" if name == NINE else "size"
    for path, sha in model["files"].items():
        verify(bundle / path, sha)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / path, root / path)
    runtime_files = {path: sha for path, sha in model["files"].items() if not path.startswith("training/")}
    if name == PRISM:
        adapter = "adapters/duplex-attention.safetensors"
        write(root / "profile.json", model["profile"])
        runtime_files["profile.json"] = digest(root / "profile.json")
        alternate = json.loads((base / "profile-expression.json").read_text())
        alternate["connector"] = "connector-parent"
        write(root / "profile-expression.json", alternate)
        (root / "connector-parent").mkdir()
        for filename in ("bridge.safetensors", "bridge_config.json"):
            path = "connector/" + filename
            verify(args.parent_connector / filename, checksums[path])
            shutil.copyfile(args.parent_connector / filename, root / "connector-parent" / filename)
        manifest["previous_default_adapter"] = manifest["default_adapter"]
        manifest["default_adapter"] = {adapter: {"profile": "profile.json", "method": "joint native duplex",
                                                "updates": 120, "parent_adapter_sha256": model["initial"]["adapter"]}}
        manifest["alternate_profiles"] = {"profile-expression.json": "historical expression adapter and parent connector"}
        manifest["live_decoding"]["requires_suite_commit"] = source
    else:
        manifest["previous_runtime"] = manifest["runtime"]
        manifest["runtime"] = {"npm_package": RUNTIME, "launcher": "phosphor", "profile": "phosphor-profile.json",
                               "repository": "https://github.com/robit-man/phosphor-harness"}
    descriptor = {"schema": SCHEMA, "model": name, "status": "experimental", "source": source,
                  "runtime": RUNTIME, "files": runtime_files,
                  "trunk_sha256": model["trunk_sha256" if name == NINE else "model_index_sha256"]}
    write(root / DESCRIPTOR, descriptor)
    manifest["duplex_graft"] = {"path": DESCRIPTOR, "sha256": digest(root / DESCRIPTOR),
                                "status": "experimental", "parent": LOCK["parents"][name]}
    for path in root.rglob("*"):
        if path.is_file():
            entries[path.relative_to(root).as_posix()] = {"sha256": digest(path), length: path.stat().st_size}
    write(root / "manifest.json", manifest)


def publish(name, root, verify_only):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    repo = "cudabenchmarktest/" + name
    parent = LOCK["parents"][name]
    staged = {file.relative_to(root).as_posix(): file for file in root.rglob("*") if file.is_file()}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, path = line.split("  ", 1)
        if path in staged:
            verify(staged[path], sha)
    current = api.model_info(repo, revision="main", token=False, files_metadata=True)
    if current.sha == parent:
        if verify_only:
            raise ValueError(f"{name} has not been published")
        commit = api.create_commit(
            repo_id=repo, repo_type="model", revision="main", parent_commit=parent,
            operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(file))
                        for path, file in sorted(staged.items())],
            commit_message="Document and pin the experimental Phosphor native duplex grafts")
        print("Published", repo, commit.oid, flush=True)
        current = api.model_info(repo, revision=commit.oid, token=False, files_metadata=True)
    files = {item.rfilename: item for item in current.siblings}
    for path, file in sorted(staged.items()):
        item = files[path]
        if item.size != file.stat().st_size or (item.lfs and item.lfs.sha256 != digest(file)):
            raise ValueError(f"Hub inventory mismatch for {repo}/{path}")
        downloaded = Path(hf_hub_download(repo, path, revision=current.sha, token=False))
        verify(downloaded, digest(file))
    if name == VOICE and files["model.safetensors"].lfs.sha256 != LOCK["speech"]["speech/e2/model.safetensors"]:
        raise ValueError("Voice checkpoint mismatch")
    print("Verified", repo, current.sha, len(staged), "files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "publish", "verify"])
    parser.add_argument("--model", choices=NAMES, action="append")
    for key in ("base", "output", "phosphor", "prism", "voice", "parent-connector"):
        parser.add_argument("--" + key, required=key == "output", type=Path)
    args = parser.parse_args()
    for name in args.model or NAMES:
        if args.action == "stage":
            source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
            stage(name, args, source)
        else:
            publish(name, args.output / name, args.action == "verify")


if __name__ == "__main__":
    main()
