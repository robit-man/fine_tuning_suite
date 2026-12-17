"""Publish compatible learned affect controls and actual-worker evidence on both bundles."""
from argparse import ArgumentParser
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download

from audit_opening_breath import digest, read_pinned, write_json
from score_e2_word_progress import verify_manifest
from training_suite.sophon_affect import AffectProfile, GRADES, STYLES


CONTROL = "speech/affect-controls.json"
EVIDENCE = "speech/affect-controls-qualification.json"
MODEL = "speech/e2/model.safetensors"
REPOS = {"Phosphor": "cudabenchmarktest/Phosphor", "Phosphor-Prism": "cudabenchmarktest/Phosphor-Prism"}


def load(path):
    return read_pinned(path, digest(path))


def publish(args):
    verify_manifest(args.qualification / "evidence.sha256")
    verify_manifest(args.qualification / "physical-evidence.sha256")
    profile = AffectProfile.load(args.profile)
    observation = load(args.qualification / "audibility.json")["summary"]
    captures = load(args.qualification / "summary.json")["rows"]
    if (observation["recordings"] != 1 + len(STYLES) * len(GRADES)
            or observation["both_transcripts_exact"] != observation["recordings"]
            or observation["final_word_supported"] != observation["recordings"]
            or observation["full_scale_recordings"] or observation["oversampled_peak_above_full_scale"]
            or any(row["status"] != "captured" for row in captures)):
        raise ValueError("Current explicit live style/grade protocol missed a word or peak check")
    if len({row["sha256"] for row in captures}) != len(captures):
        raise ValueError("Actual style/grade outputs are not distinct")
    api = HfApi()
    token = get_token()
    if not token:
        raise RuntimeError("No authenticated Hub credential is available")
    args.out.mkdir(exist_ok=True)
    descriptor = args.out / "qualification.json"
    write_json(descriptor, {
        "schema": "phosphor.voice.affect-controls-qualification.v1",
        "delivery": "Optional reply-leading affect style/grade metadata, retained native inline vocal events and emphasis. "
                    "The learned acoustic response runs within each selected request's original causal PCM path.",
        "profile_sha256": digest(args.profile), "active_e2_sha256": args.e2_sha256,
        "styles": sorted(profile.commands), "grades": list(GRADES),
        "scope": "Actual native free text-to-PCM synthesis on one fixed sentence with exhaustive explicit style/grade "
                 "negotiation, independent ASR and peak checks. Generalization, perceptual direction and spontaneous "
                 "conversation selection require distinct evaluation.",
        "audibility": observation, "physical": load(args.qualification / "physical.json")["rows"],
        "qualification_evidence_sha256": digest(args.qualification / "physical-evidence.sha256"),
    })
    results = {}
    for name, repo in REPOS.items():
        out = args.out / name
        out.mkdir(exist_ok=True)
        receipt = out / "public-verification.json"
        if receipt.exists():
            results[name] = load(receipt)
            continue
        info = api.model_info(repo, revision="main", files_metadata=True, token=False)
        sib = {item.rfilename: item for item in info.siblings}
        if sib[MODEL].lfs.sha256 != args.e2_sha256:
            raise ValueError(f"Active native voice weights changed for {name}")
        revision = info.sha
        files = {filename: Path(hf_hub_download(repo, filename, revision=revision, token=False))
                 for filename in ("manifest.json", "README.md", "SHA256SUMS")}
        manifest = load(files["manifest.json"])
        inventory = manifest.get("weights", manifest.get("files"))
        size_key = "size_bytes" if "size_bytes" in inventory[MODEL] else "size"
        for path, source in ((CONTROL, args.profile), (EVIDENCE, descriptor)):
            inventory[path] = {"sha256": digest(source), size_key: source.stat().st_size}
        manifest.setdefault("voice_components", {})["active_affect_controls"] = {
            "path": CONTROL, "sha256": digest(args.profile), "schema": "phosphor.voice.affect-controls-qualification.v1",
            "qualification": EVIDENCE, "controls": list(STYLES), "grades": list(GRADES),
            "runtime": "Optional contextual voice delivery metadata in a compatible updated Phosphor harness"}
        manifest["voice_components"]["active_affect_qualification"] = {"path": EVIDENCE, "sha256": digest(descriptor)}
        write_json(out / "manifest.json", manifest)
        readme = files["README.md"].read_text()
        if "## Contextual speech affect controls" not in readme:
            readme += ("\n\n## Contextual speech affect controls\n\n"
                       "Compatible clients can choose one of 18 learned delivery styles at light or strong strength. "
                       "The optional [affect=style:grade] directive is request metadata and is not pronounced. "
                       "Ordinary speech can use the unmodified acoustic path. The "
                       "[actual Talker qualification](speech/affect-controls-qualification.json) records the fixed "
                       "37-condition word and peak evidence. Broader emotion perception and live interaction evaluation remain separate.\n")
        (out / "README.md").write_text(readme)
        sums = {}
        for line in files["SHA256SUMS"].read_text().splitlines():
            hash_value, filename = line.split(maxsplit=1)
            sums[filename.strip()] = hash_value
        sums.update({CONTROL: digest(args.profile), EVIDENCE: digest(descriptor),
                     "manifest.json": digest(out / "manifest.json"), "README.md": digest(out / "README.md")})
        (out / "SHA256SUMS").write_text("".join(f"{value}  {path}\n" for path, value in sums.items()))
        updates = {CONTROL: args.profile, EVIDENCE: descriptor, **{file: out / file for file in files}}
        commit = api.create_commit(repo_id=repo, repo_type="model", token=token,
            revision="main", parent_commit=revision, commit_message="Expose native learned contextual affect controls and actual Talker evaluation",
            operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(file)) for path, file in updates.items()])
        for path, file in updates.items():
            fetched = Path(hf_hub_download(repo, path, token=False, revision=commit.oid))
            if digest(fetched) != digest(file):
                raise ValueError(f"Published affect component mismatch for {name}/{path}")
        after = api.model_info(repo, revision=commit.oid, files_metadata=True, token=False)
        if next(item.lfs.sha256 for item in after.siblings if item.rfilename == MODEL) != args.e2_sha256:
            raise ValueError("Published active native E2 weight unexpectedly changed")
        results[name] = {"repo": repo, "revision": commit.oid, "affect_sha256": digest(args.profile),
                         "weight_sha256": args.e2_sha256}
        write_json(receipt, results[name])
        print(name, commit.oid, "public verified", flush=True)
    write_json(args.out / "public-verification.json", results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("profile", "qualification", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--e2-sha256", required=True)
    publish(parser.parse_args())
