"""Learn a shared opening offset through the original frozen speech-code adapter."""

import os
from argparse import ArgumentParser
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from label_delivery_codes import weighted_openings
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.analysis_encoder import native_scale
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter


def reserve_device(gpu, budget):
    if (
        not gpu.startswith("GPU-")
        or "," in gpu
        or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu
        or torch.cuda.device_count() != 1
        or budget <= 0
    ):
        raise ValueError("Require one broker-reserved CUDA device")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(budget * 1024**2 / torch.cuda.get_device_properties(0).total_memory)


def tokenized(text):
    return tuple(words(MARKUP.sub("", text)))


def admitted(plan, codes, exclude, audit):
    if codes["distribution"] != weighted_openings(codes["rows"]) or any(
        r["split"] != "train" for r in codes["rows"]
    ):
        raise ValueError("Unverified training distribution")
    hold = {tokenized(text) for _, _, text in exclude}
    synthetic = {tuple(row["text"]) for row in codes["rows"]}
    if not synthetic <= hold:
        raise ValueError("Exclude every synthetic script from the native fit")
    test = plan["panel"]
    cases = read_pinned(Path(test["path"]) / "summary.json", test["summary"])["rows"]
    if (
        any(tokenized(row["tagged_text"]) in synthetic for row in cases)
        or [[row["id"], row["language"], row["tagged_text"]] for row in cases] != exclude[: len(cases)]
    ):
        raise ValueError("Training text leaked into the native replay")
    train = plan["train"]
    folder = Path(train["path"])
    source = read_pinned(folder / "source.json", train["source"])
    if (
        source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["arm"] != "stock"
        or source["upstream_commit"] != audit["source_revision"]
        or source["audit_sha256"] != plan["audit"]
    ):
        raise ValueError("Changed Talker training source")
    rows = read_pinned(folder / "summary.json", train["summary"])["rows"]
    register = read_pinned(folder.parent / "registered-word-targets.json", plan["cadence"])
    ids = {}
    for item in register["qualified"]:
        if item["anchors"][0]["word_index"] != 0:
            continue
        if (
            item["split"] != "train"
            or ids.setdefault(item["native_reference"], item["speaker_id"]) != item["speaker_id"]
        ):
            raise ValueError("Inconsistent training identity")
    split = {speaker: fold for fold, speaker in plan["split"].items()}
    if len(split) != 2 or set(split.values()) != {"train", "validation"}:
        raise ValueError("Need separate reference groups")
    groups = {name: {} for name in split.values()}
    scripts = set()
    for row in rows:
        key = row["id"]
        if key not in ids:
            continue
        script = tokenized(row["tagged_text"])
        path = folder / (key + ".safetensors")
        if (
            not script
            or script in hold
            or script in scripts
            or not row["native_replay_exact"]
            or row["native_adapter_plans"][0] != [0, 3, 0, 2]
            or digest(path) != row["latent_sha256"]
        ):
            raise ValueError("Overlapping text or invalid first adapter context")
        frames = load_file(path)["frames"][:3].float()
        if frames.shape != (3, 5120) or not torch.isfinite(frames).all():
            raise ValueError("Invalid native sequence")
        groups[split[ids.pop(key)]][key] = frames
        scripts.add(script)
    if ids or not all(groups.values()):
        raise ValueError("Incomplete speaker split")
    return groups


def shift(frames, offset):
    """The adapter sees a modified first frame. Autoregressive state is unchanged."""
    return torch.cat((frames[:, :1] + offset, frames[:, 1:]), dim=1)


def loss_parts(candidate, teacher, target):
    logits, _, residual = candidate
    original, _, detail = teacher
    # Only the first eight codes from this three-frame window are emitted.
    opening = -(logits[:, :, 0].log_softmax(1) * target).sum(1).mean()
    keep = F.kl_div(logits[:, :, 1:8].log_softmax(1), original[:, :, 1:8].softmax(1), reduction="batchmean") / 7
    continuous = (residual[:, :16] - detail[:, :16]).square().mean()
    return opening, keep, continuous


@torch.no_grad()
def evaluate(adapter, frames, offset, target):
    reference = adapter(frames)
    result = adapter(shift(frames, offset))
    first, keep, continuous = loss_parts(result, reference, target)
    old = reference[0][:, :, :8].argmax(1)
    new = result[0][:, :, :8].argmax(1)
    return {
        "examples": len(frames),
        "stock_codes": old.tolist(),
        "predicted_codes": new.tolist(),
        "stock_first_nll": float(loss_parts(reference, reference, target)[0]),
        "first_nll": float(first),
        "later_kl": float(keep),
        "residual_mse": float(continuous),
        "stock_in_quiet_set": int((target[old[:, 0]] > 0).sum()),
        "in_quiet_set": int((target[new[:, 0]] > 0).sum()),
        "other_changed": int((new[:, 1:] != old[:, 1:]).sum()),
        "other_total": 7 * len(frames),
    }


def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    codes = read_pinned(args.codes, plan["targets"])
    groups = admitted(plan, codes, read_pinned(args.exclude, plan["exclude"]), audit)
    torch.manual_seed(plan["seed"])
    adapter = _load_adapter(
        args.upstream,
        args.model / "e2/config.json",
        args.model / "e2/model.safetensors",
        audit,
        torch.device("cuda"),
    )
    _, scale = native_scale(args.model / "talker220/model.safetensors", audit)
    scale = scale.cuda()
    frames = {k: torch.stack(list(chunk.values())).cuda() for k, chunk in groups.items()}
    target = torch.zeros(6561, device="cuda")
    for item in codes["distribution"]:
        target[item["code"]] = item["weight"]
    x = frames["train"]
    with torch.no_grad():
        original = adapter(x)
    parameter = torch.nn.Parameter(torch.zeros_like(scale))
    optimizer = torch.optim.Adam([parameter], lr=plan["learning_rate"])
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    for step in range(1, plan["steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        opening, keep, continuous = loss_parts(adapter(shift(x, parameter * scale)), original, target)
        loss = opening + 5 * keep + continuous + 0.5 * parameter.square().mean()
        if not loss.isfinite():
            raise ValueError("Nonfinite opening fit")
        loss.backward()
        optimizer.step()
        print(
            f"{step}/{plan['steps']} step={step} target_nll={float(opening.detach()):.5f} preserved_kl={float(keep.detach()):.5f}",
            flush=True,
        )
    offset = parameter.detach() * scale
    print("validation started", flush=True)
    stats = {name: evaluate(adapter, batch, offset, target) for name, batch in frames.items()}
    if not offset.isfinite().all() or any(
        not torch.equal(batch, shift(batch, offset * 0)) for batch in frames.values()
    ):
        raise ValueError("Invalid offset or non-exact zero")
    save_file({"offset": offset.cpu()}, args.out / "offset.safetensors")
    write_json(
        args.out / "fit.json",
        {
            "scope": "Offline first-frame offset for isolated acoustic replay. Original generation state unchanged.",
            "plan_sha256": args.plan_sha256,
            "weights": digest(args.out / "offset.safetensors"),
            "reference_ids": {k: list(v) for k, v in groups.items()},
            "provider_rows": len(codes["rows"]),
            "quiet_rows": sum(row["eligible"] for row in codes["rows"]),
            "stats": stats,
            "offset_rms_normalized": float(parameter.detach().square().mean().sqrt()),
            "training_code_sha256": digest(Path(__file__)),
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("audit", "model", "plan", "codes", "exclude", "upstream", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
