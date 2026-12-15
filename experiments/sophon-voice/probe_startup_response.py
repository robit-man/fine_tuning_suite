"""Factor the initial HiFT response into acoustic context and incoming features."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_acoustics import OpeningAcoustics, engine_for
from fit_opening_codes import reserve_device
from probe_opening_excitation import summarize
from safetensors.torch import load_file

HOP = 480
HISTORY = 40
CONDITIONS = ("stock", "joint", "quiet2", "quiet3", "quiet4", "silence")
CONTEXTS = ("cold", "floor", "repeat")
WINDOWS = (0, 40, 80, 120)


def quiet_waveforms(folder, checksum, codes):
    path = folder / "takes.jsonl"
    if digest(path) != checksum:
        raise ValueError("Different training manifest")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    eligible = {row["id"]: row["sha256"] for row in codes["rows"] if row["eligible"]}
    waves = {}
    for row in rows:
        if not row["quiet_opening_eligible"]:
            continue
        key = row["id"]
        if (
            row["split"] != "train"
            or key in waves
            or eligible.get(key) != row["sha256"]
            or row["file"] != f"provider/{key}.wav"
            or Path(key).name != key
        ):
            raise ValueError("Unregistered opening")
        x = pcm16(folder / row["file"], row["sha256"])[: 24 * 320]
        if len(x) != 24 * 320 or np.max(np.mean(x[:960].reshape(8, 120) ** 2, axis=1)) > 1e-5:
            raise ValueError("Short or nonquiet reference")
        waves[key] = x
    if waves.keys() != eligible.keys() or len(waves) != 16:
        raise ValueError("Missing training examples")
    return waves


def reference_mels(waves, pins):
    from vllm_omni.model_executor.models.cosyvoice3 import utils
    from vllm_omni.utils import audio

    if [digest(Path(m.__file__)) for m in (utils, audio)] != pins:
        raise ValueError("Frontend changed")
    x = torch.tensor(np.stack([*waves.values(), np.zeros(7680)]), dtype=torch.float32)
    mels = utils.mel_spectrogram(
        x,
        n_fft=1920,
        num_mels=80,
        sampling_rate=24000,
        hop_size=HOP,
        win_size=1920,
        fmin=0,
        fmax=None,
        center=False,
    )
    if mels.shape != (17, 80, 16) or not torch.isfinite(mels).all():
        raise ValueError("Unexpected log mel layout")
    # Only a reference statistic is used. Never splice a recorded waveform into a render.
    return mels[:-1].quantile(0.5, dim=0, keepdim=True), mels[-1:]


def excitation_for(engine, hift, mel):
    with torch.no_grad():
        pitch = hift.f0_predictor(mel.double(), finalize=False).to(mel)
        source = engine.EN._HA.patch(hift)
        source._abs = [(None, None, True, 0)] * len(mel)
        try:
            signal, _, _ = hift.m_source(hift.f0_upsamp(pitch[:, None]).transpose(1, 2))
        finally:
            source._abs = None
        return signal.transpose(1, 2)


def decode(hift, mel, excitation, mode="cold", silence=None):
    pad = hift.f0_predictor.condnet[0].causal_padding
    x = mel[:, :, :-pad]
    if excitation.shape != (len(mel), 1, x.shape[-1] * HOP):
        raise ValueError("Incompatible excitation clock")
    offset = 0
    if mode != "cold":
        if mode not in CONTEXTS or (mode == "floor" and silence is None):
            raise ValueError("Unknown or missing history")
        history = silence if mode == "floor" else x
        x = torch.cat((history[:, :, :1].expand(len(mel), -1, HISTORY), x), dim=-1)
        offset = HISTORY * HOP
        excitation = torch.nn.functional.pad(excitation, (offset, 0))
    # Count the same emitted samples in every diagnostic. No prefix in fit or replay.
    return hift.decode(x, excitation, finalize=False)[:, offset:]


def variants(mel, adjusted, quiet, silence):
    yield "stock", mel
    yield "joint", adjusted
    for n in (2, 3, 4):
        yield f"quiet{n}", torch.cat((quiet[:, :, :n], mel[:, :, n:]), dim=2)
    yield "silence", silence


def compare(arrays, ids):
    metrics = {}
    for name, data in arrays.items():
        rows = summarize(data, ids, WINDOWS)
        cold = arrays[name.split("_")[0] + "_cold"]
        for row in rows:
            i = row["start_ms"] * 24
            diff = data[:, i : i + 960].astype(np.float64) - cold[:, i : i + 960]
            row["median_difference_rms"] = float(np.median(np.sqrt((diff**2).mean(1))) / 32768)
        metrics[name] = rows
    for name in ("stock_cold", "joint_cold"):
        if metrics[name][0]["pairs"] != 318:
            raise ValueError("Control coverage changed")
    return metrics


@torch.no_grad()
def run(args):
    reserve_device(args.gpu, args.memory_mib)
    root = args.plan.parent
    spec = read_pinned(root / "response-plan.json", args.response_plan_sha256)
    plan = read_pinned(args.plan, spec["plan"])
    audit = read_pinned(args.audit, plan["audit"])
    fit = read_pinned(root / "parent-fit/fit.json", spec["fit"])
    weights = root / "parent-fit/joint.safetensors"
    folder = Path(plan["panel"]["path"])
    panel = read_pinned(folder / "summary.json", plan["panel"]["summary"])
    rows = {row["id"]: row for row in panel["rows"]}
    prior = Path(spec["probe"])
    control = read_pinned(prior / "summary.json", spec["summary"])
    ids = control["cases"]
    path = prior / "windows.npz"
    if (
        digest(path) != control["pcm_sha256"]
        or fit["plan_sha256"] != spec["plan"]
        or digest(weights) != fit["weights"]["joint"]
        or control["first_windows_exact"] != 56
        or len({r["id"] for r in ids}) != 28
        or spec["conditions"] != list(CONDITIONS)
        or spec["contexts"] != list(CONTEXTS)
        or spec["history"] != HISTORY
        or spec["windows"] != list(WINDOWS)
    ):
        raise ValueError("Incompatible startup experiment")
    with np.load(path) as archive:
        baseline = {k: archive[k + "_original"] for k in ("stock", "joint")}
    waves = quiet_waveforms(Path(spec["corpus"]), spec["takes"], read_pinned(root / "codes.json", plan["targets"]))
    quiet, silence = reference_mels(waves, spec["frontend"])
    model = OpeningAcoustics()
    model.load_state_dict(load_file(weights))
    model.eval().cuda()
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    outputs = {f"{arm}_{ctx}": [] for arm in CONDITIONS for ctx in CONTEXTS}
    exact = done = 0
    for i, case in enumerate(ids):
        key = case["id"]
        row = rows[key]
        latent = folder / (key + ".safetensors")
        if (
            Path(key).name != key
            or digest(latent) != row["latent_sha256"]
            or row["native_adapter_plans"][0] != [0, 3, 0, 2]
            or row["native_decoder_batches"][0] != 1
        ):
            raise ValueError("Changed original window")
        frames = load_file(latent, device="cuda")["frames"]
        r = engine.Render(core, row["language"])
        r.ad_apply(engine.ad_batch(core, [frames[None, :3].float()])[0], [0, 3, 0, 2])
        block, final = r.take(True, len(frames))
        if final or block.shape[-1] != 16:
            raise ValueError("Unexpected opening schedule")
        mel = engine.e2b_all(core.eb, [(r.v2, block)])[0]
        source = excitation_for(engine, core.hift, mel)
        for arm, values in variants(mel, model(mel), quiet.to(mel), silence.to(mel)):
            for ctx in CONTEXTS:
                audio = decode(core.hift, values, source, ctx, silence.to(mel))
                if not torch.isfinite(audio).all():
                    raise ValueError("Nonfinite audio")
                rendered = engine.Render(core, row["language"]).after_wav(audio, 0)
                pcm = (np.clip(rendered, -1, 1) * 32767).astype("<i2")
                if pcm.shape != baseline["stock"][i].shape:
                    raise ValueError("Window length changed")
                if arm in baseline and ctx == "cold":
                    if not np.array_equal(pcm, baseline[arm][i]):
                        raise ValueError(f"Original PCM changed for {key} {arm}")
                    exact += 1
                outputs[f"{arm}_{ctx}"].append(pcm)
                done += 1
                print(f"{done}/{len(ids) * len(outputs)} {key} {arm} {ctx}", flush=True)
    arrays = {k: np.stack(v) for k, v in outputs.items()}
    path = args.out / "windows.npz"
    np.savez_compressed(path, **arrays)
    write_json(
        args.out / "summary.json",
        {
            "cases": ids,
            "quiet_ids": list(waves),
            "first_windows_exact": exact,
            "plan_sha256": args.response_plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "pcm_sha256": digest(path),
            "measurements": compare(arrays, ids),
            "scope": spec["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "out", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--response-plan-sha256", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    run(cli.parse_args())
