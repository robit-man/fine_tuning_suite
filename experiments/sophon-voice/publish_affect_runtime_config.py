"""Activate portable learned-affect runtime configuration for the published voice bundles."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download


REPOS = ("Phosphor", "Phosphor-Prism")
WEIGHT = "speech/e2/model.safetensors"
CONTROL = "speech/affect-controls.json"
PROFILES = ("profile.json", "profile-expression.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def verify_active(info, weight, controls):
    assets = {row.rfilename: row for row in info.siblings}
    if assets[WEIGHT].lfs.sha256 != weight or CONTROL not in assets:
        raise ValueError("Public active voice weights or learned control inventory changed")
    local = Path(hf_hub_download(info.id, CONTROL, revision=info.sha, token=False))
    if digest(local) != controls:
        raise ValueError("Public active affect control profile changed")


def publish(args):
    revision = subprocess.check_output(["git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip()
    version = json.loads((args.harness / "package.json").read_text())["version"]
    if revision != args.harness_revision or version != args.harness_version:
        raise ValueError("Harness source revision or package version differs from the publication request")
    subprocess.run(["git", "-C", str(args.harness), "diff", "--quiet", "HEAD", "--", "sophon_harness/affect_policy.py", "package.json"], check=True)
    guidance = runpy.run_path(str(args.harness / "sophon_harness/affect_policy.py"))["DELIVERY_SELECTION_GUIDANCE"]
    token = get_token()
    if not token:
        raise RuntimeError("An authenticated Hub credential is required")
    api = HfApi()
    results = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in REPOS:
        repo = f"cudabenchmarktest/{name}"
        out = args.out / name
        out.mkdir(exist_ok=True)
        receipt = out / "public-verification.json"
        if receipt.exists():
            results[name] = json.loads(receipt.read_text())
            continue
        info = api.model_info(repo, revision="main", files_metadata=True, token=False)
        verify_active(info, args.e2_sha256, args.affect_sha256)
        filenames = ["README.md", "manifest.json", "SHA256SUMS"]
        if name == "Phosphor-Prism":
            filenames.extend(PROFILES)
        previous = {filename: Path(hf_hub_download(repo, filename, revision=info.sha, token=False))
                    for filename in filenames}
        manifest = json.loads(previous["manifest.json"].read_text())
        inventory = manifest.get("weights", manifest.get("files"))
        size_key = "size_bytes" if "size_bytes" in inventory[WEIGHT] else "size"
        runtime = {"harness_version": args.harness_version, "harness_revision": args.harness_revision,
                   "fine_tuning_suite_revision": args.suite_revision,
                   "delivery_policy": "Natural context-selective delivery and explicit supported style requests. "
                                      "The marker remains silent native speech metadata.",
                   "qualification": "37 fixed-sentence explicit native synthesis cases passed dual ASR and peak checks. "
                                    "Separate contextual selection qualification is ongoing."}
        if name == "Phosphor":
            manifest["runtime"].update(revision=args.harness_revision, version="v" + args.harness_version,
                                       npm_package="phosphor-harness@" + args.harness_version)
        else:
            runtime["profiles"] = {}
            for filename in PROFILES:
                data = json.loads(previous[filename].read_text())
                data["speech_affect"] = True
                data["qwen4"]["defer_eos_in_native_blocks"] = True
                if guidance not in data["system_prompt"]:
                    data["system_prompt"] += "\n\n" + guidance
                path = out / filename
                write(path, data)
                inventory[filename] = {"sha256": digest(path), size_key: path.stat().st_size}
                runtime["profiles"][filename] = digest(path)
        manifest["active_affect_runtime"] = runtime
        readme = previous["README.md"].read_text()
        heading = "## Active affect runtime configuration"
        if heading not in readme:
            readme += (f"\n\n{heading}\n\nInstall Phosphor Harness {args.harness_version} or later. "
                       "Managed installations automatically refresh the active voice and learned control files. "
                       "The portable Prism profiles enable the learned affect interface and native assistant block completion. "
                       f"The compatible Fine-Tuning Suite runtime revision is `{args.suite_revision}`. "
                       "The native synthesis qualification covers the explicit controls; contextual cue selection and "
                       "perceptual qualification remain ongoing.\n")
        (out / "README.md").write_text(readme)
        if "README.md" in inventory:
            inventory["README.md"] = {"sha256": digest(out / "README.md"), size_key: (out / "README.md").stat().st_size}
        write(out / "manifest.json", manifest)
        sums = {filename.strip(): value for value, filename in
                (line.split(maxsplit=1) for line in previous["SHA256SUMS"].read_text().splitlines())}
        for filename in filenames:
            if filename != "SHA256SUMS":
                sums[filename] = digest(out / filename)
        (out / "SHA256SUMS").write_text("".join(f"{value}  {filename}\n" for filename, value in sums.items()))
        commit = api.create_commit(repo_id=repo, repo_type="model", token=token, revision="main",
                                   parent_commit=info.sha, commit_message="Activate current Phosphor voice runtime and portable affect profiles",
                                   operations=[CommitOperationAdd(path_in_repo=filename, path_or_fileobj=str(out / filename))
                                               for filename in filenames])
        for filename in filenames:
            path = Path(hf_hub_download(repo, filename, revision=commit.oid, token=False))
            if digest(path) != digest(out / filename):
                raise ValueError(f"Public runtime configuration mismatch: {repo}/{filename}")
        verify_active(api.model_info(repo, revision=commit.oid, files_metadata=True, token=False),
                      args.e2_sha256, args.affect_sha256)
        results[name] = {"repo": repo, "revision": commit.oid, "harness_version": args.harness_version,
                         "weight_sha256": args.e2_sha256, "affect_sha256": args.affect_sha256,
                         "profiles": runtime.get("profiles", {})}
        write(receipt, results[name])
        print(name, commit.oid, "public verified", flush=True)
    write(args.out / "public-verification.json", results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("harness-version", "harness-revision", "suite-revision", "e2-sha256", "affect-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    publish(parser.parse_args())
