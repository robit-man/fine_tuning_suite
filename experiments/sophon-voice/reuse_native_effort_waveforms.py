"""Stage exact fitting replays independently reproduced by two original Talker runs."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice import latent_targets


PLAN_FIELDS = ("delivery_panel_sha256", "panel_sha256", "search_sha256")
ARTIFACTS = ((".safetensors", "latent_sha256"), (".wav", "waveform_sha256"), ("-replay.wav", "replay_sha256"))


def recipe(root, plan_pin):
    plan = read_pinned(root / "search.json", plan_pin)
    if plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False:
        raise ValueError("Original waveform reuse is restricted to the registered fitting cohort")
    panel = latent_targets.read_panel(root / "panel.json", plan["panel_sha256"])
    vectors_path = root / "vectors.safetensors"
    if digest(vectors_path) != plan["vectors_sha256"]:
        raise ValueError("The native condition vectors do not match the fitting plan")
    vectors = load_file(vectors_path)
    keys = {take for take, _, _ in panel}
    if keys != set(plan["trials"]) or keys != set(plan["seeds"]) or not set(vectors) <= keys:
        raise ValueError("Fitting trial labels or seeds differ from the panel")
    vectors = {key: vectors.get(key) for key in keys}
    if latent_targets.delivery_panel_digest(vectors, plan["seeds"]) != plan["delivery_panel_sha256"]:
        raise ValueError("The seeded conditioning panel changed")
    identities = {}
    for take, language, text in panel:
        condition = vectors[take]
        checksum = latent_targets.delivery_condition_digest(condition) if condition is not None else None
        trial = plan["trials"][take]
        if trial["condition_sha256"] != checksum:
            raise ValueError(f"Frozen fitting trial condition differs for {take}")
        identity = trial["source_case"], checksum, plan["seeds"][take], language, text
        if identity in identities:
            raise ValueError("Duplicate native waveform identity in fitting plan")
        identities[identity] = take
    return plan, identities


def archive(root, evidence_pin):
    evidence = root / "render-evidence.sha256"
    if digest(evidence) != evidence_pin:
        raise ValueError(f"Original render evidence changed for {root.name}")
    subprocess.run(["sha256sum", "--strict", "--status", "-c", str(evidence)], check=True)
    pins = {Path(name).resolve(): checksum for checksum, name in
            (row.split("  ", 1) for row in evidence.read_text().splitlines())}
    render = root / "plan" / "render"
    source = read_pinned(render / "source.json", pins[render / "source.json"])
    summary = read_pinned(render / "summary.json", pins[render / "summary.json"])
    plan, identities = recipe(render.parent, source["search_sha256"])
    count = len(identities)
    rows = {row["id"]: row for row in summary["rows"]}
    if (len(summary["rows"]) != count or set(rows) != set(identities.values())
            or any(summary[field] != count for field in ("planned", "completed", "replay_exact"))
            or source["audit_sha256"] != plan["inputs"]["audit"]["sha256"]
            or any(source[field] != plan[field] for field in PLAN_FIELDS if field != "search_sha256")
            or any(not row["native_replay_exact"] or row["waveform_sha256"] != row["replay_sha256"]
                   for row in rows.values())):
        raise ValueError(f"Archive does not cover its original fitting render exactly: {root.name}")
    return render, source, plan, {key: rows[take] for key, take in identities.items()}


def stage(root, plan_pin, archives, gpu):
    plan, desired = recipe(root, plan_pin)
    first, second = archives
    render_a, source_a, plan_a, rows_a = archive(*first)
    render_b, source_b, plan_b, rows_b = archive(*second)
    if first[0] == second[0] or source_a["search_sha256"] == source_b["search_sha256"]:
        raise ValueError("Require two distinct sealed original renderer runs")
    contract_a = {key: value for key, value in source_a.items() if key not in PLAN_FIELDS}
    contract_b = {key: value for key, value in source_b.items() if key not in PLAN_FIELDS}
    expected = {"capture_code_sha256": digest(Path(latent_targets.__file__)), "independent_render_phase": True,
                "waveform_seed": "pinned_per_utterance", "seed": 20261214, "decoder_steps": 2,
                "sample_rate_hz": 24_000, "cursors": "pre_step_native_cursor_for_each_emitted_frame",
                "dtype": "native_stream_frames", "scope": "Native-generated latent and waveform pairs",
                "audit_sha256": plan["inputs"]["audit"]["sha256"], "voice_sha256": source_a["voice_sha256"]}
    if (contract_a != expected or contract_b != expected or plan["inputs"] != plan_a["inputs"]
            or plan["inputs"] != plan_b["inputs"] or {row["id"] for row in plan["cases"]}
            != {row["id"] for row in plan_a["cases"]} or {row["id"] for row in plan["cases"]}
            != {row["id"] for row in plan_b["cases"]}):
        raise ValueError("The fitting cohorts or original renderer contracts differ")
    ready = {render.name + "-" + str(index): digest(render / "ready.json")
             for index, render in enumerate((render_a, render_b), 1)}
    for render, pin in zip((render_a, render_b), ready.values(), strict=True):
        if read_pinned(render / "ready.json", pin)["gpu"] != gpu:
            raise ValueError("The archived waveforms came from a different CUDA device")

    output = root / "render"
    if output.exists():
        raise FileExistsError(output)
    reused = []
    with TemporaryDirectory(prefix=".native-reuse-", dir=root) as temporary:
        staged = Path(temporary) / "render"
        staged.mkdir()
        for key, target in desired.items():
            left, right = rows_a.get(key), rows_b.get(key)
            if left is None or right is None or any(left[field] != right[field] for _, field in ARTIFACTS):
                continue
            for suffix, field in ARTIFACTS:
                name_a, name_b = render_a / f"{left['id']}{suffix}", render_b / f"{right['id']}{suffix}"
                destination = staged / f"{target}{suffix}"
                if digest(name_a) != left[field] or digest(name_b) != right[field]:
                    raise ValueError(f"Archived original bytes changed for {target}")
                copyfile(name_b, destination)
                if digest(destination) != right[field]:
                    raise ValueError(f"Staged original bytes changed for {target}")
            write_json(staged / f"{target}.json", dict(right, id=target))
            reused.append({"take": target, "first_take": left["id"], "second_take": right["id"],
                           "waveform_sha256": right["waveform_sha256"]})
        write_json(staged / "source.json", expected | {"search_sha256": plan_pin, "panel_sha256": plan["panel_sha256"],
                                                       "delivery_panel_sha256": plan["delivery_panel_sha256"]})
        receipt = {"search_sha256": plan_pin, "cuda_device": gpu, "matched": len(reused),
                   "fresh": len(desired) - len(reused), "takes": reused,
                   "archives": [{"evidence_sha256": evidence, "search_sha256": source["search_sha256"],
                                 "ready_sha256": pin} for (_, evidence), source, pin in
                                zip(archives, (source_a, source_b), ready.values(), strict=True)]}
        write_json(staged / "reuse.json", receipt)
        staged.rename(output)
    return receipt


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--archive", nargs=2, action="append", metavar=("DIRECTORY", "EVIDENCE_SHA256"), required=True)
    args = cli.parse_args()
    if len(args.archive) != 2:
        cli.error("Provide two completed fitting archives")
    result = stage(args.root.resolve(), args.plan_sha256, [(Path(path).resolve(), pin) for path, pin in args.archive], args.gpu)
    print(f"Verified original reused renders: {result['matched']}; fresh renders required: {result['fresh']}", flush=True)
