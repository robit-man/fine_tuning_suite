"""Learn same-clock whisper reconstruction corrections from the frozen native E2."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_paired_whisper_mel import HOP_SECONDS, verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from join_icsi_breath_codec_targets import full_frames


CONTEXT = 5
UPDATES = 160


@dataclass
class Take:
    key: str
    script: str
    actor: str
    role: str
    stock: torch.Tensor
    native: torch.Tensor
    measured: torch.Tensor
    supported: torch.Tensor


def center(values):
    return values - values.mean(dim=-2, keepdim=True)


class SameTakeResidual(nn.Module):
    def __init__(self, average, scale, prior, limit):
        super().__init__()
        self.register_buffer("average", average)
        self.register_buffer("scale", scale)
        self.register_buffer("prior", prior)
        self.register_buffer("limit", limit)
        self.front = nn.Conv1d(average.numel(), 40, CONTEXT)
        self.readout = nn.Conv1d(40, prior.numel(), 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, mel, native, strength=1.):
        if strength == 0.:
            return mel
        features = center(mel)
        if native is not None:
            features = torch.cat((features, center(native)), dim=-2)
        features = ((features - self.average) / self.scale).clamp(-5., 5.)
        local = self.front(F.pad(features, (CONTEXT - 1, 0), mode="replicate"))
        delta = self.prior + self.limit * self.readout(F.silu(local)).tanh()
        return mel + strength * center(delta)


def read_take(base, meta, latent_file, latent_sha256, item, preferred):
    native = load_file(verified_file(base, latent_file, latent_sha256))
    features = load_file(verified_file(base, meta["file"], meta["sha256"]))
    stock = native["code_only_mel"][0].float()
    measured = features["speech_feat"][0].T.float()
    condition = native["e2_condition"][0].float()
    if stock.shape != measured.shape or condition.shape != measured.shape:
        raise ValueError(f"Same-take mel and E2 clocks disagree for {item['id']}")
    if not torch.equal(native["speech_codes"], features["speech_token"].long()):
        raise ValueError(f"Same-take speech codes changed for {item['id']}")
    verified = np.zeros(stock.shape[-1], dtype=bool)
    for mark in item["word_anchors"]:
        clock = mark[preferred]
        verified |= full_frames((clock["start_s"], clock["end_s"]), 0, stock.shape[-1], HOP_SECONDS)
    if not verified.any():
        raise ValueError(f"No independently supported word frames for {item['id']}-{preferred}")
    role = "neutral" if preferred == "neutral" else "whisper"
    return Take(f"{item['id']}-{role}", item["text_sha256"], item["actor"], role,
                stock, condition, measured, torch.from_numpy(verified))


def input_rows(root, extended, ears):
    short = read_manifest(root / "rendered.json", root / "render-evidence.sha256")
    reg = read_pinned(root / "registration.json", short["registration_sha256"])
    sources = {}
    for source in reg["sources"]:
        pin = source["admission"]
        inventory = read_pinned(Path(pin["path"]), pin["sha256"])
        if inventory["split"] != "train":
            raise ValueError("Original source requires a fitting-only split")
        for item in inventory["rows"]:
            sources[f'{source["bank"]}-{item["id"]}'] = {**item, "id": f'{source["bank"]}-{item["id"]}'}
    rows = []
    for row in short["rows"]:
        item = sources[row["case"]]
        role = "neutral" if row["style"] == "neutral" else "directed"
        if row["source"]["sha256"] != item[role]["sha256"]:
            raise ValueError(f"Prior original waveform mismatched for {row['id']}")
        meta = {"file": row["feature"], "sha256": row["feature_sha256"]}
        rows.append(read_take(root, meta, row["e2_targets"], row["e2_targets_sha256"], item, role))
    native = read_manifest(extended / "native.json", extended / "native-evidence.sha256")
    if native["voice_sha256"] != short["voice_sha256"]:
        raise ValueError("Capture cohorts used different baked voices")
    pins = read_pinned(extended / "inputs.json", digest(extended / "inputs.json"))
    other = {}
    for path in ears:
        bank = read_pinned(path, pins[str(path)])
        if bank["split"] != "train":
            raise ValueError("Additional source requires a fitting-only split")
        other.update({row["id"]: row for row in bank["rows"]})
    for row in native["rows"]:
        item = other[row["pair"]]
        if row["source_sha256"] != item[row["role"]]["sha256"]:
            raise ValueError(f"Additional native source changed for {item['id']}")
        rows.append(read_take(extended, row, row["latents"], row["latents_sha256"], item, row["role"]))
    if len({row.key for row in rows}) != len(rows):
        raise ValueError("Repeated same-take row")
    return reg["seed"], rows


def batch(rows):
    length = max(row.stock.shape[-1] for row in rows)
    return tuple(torch.stack([F.pad(getattr(row, key), (0, length - row.stock.shape[-1]))
                              for row in rows]) for key in ("stock", "native", "measured", "supported"))


def error(candidate, measured, supported):
    errors = (center(candidate) - center(measured)).abs().mean(1) * supported
    return (errors.sum(1) / supported.sum(1)).mean()


def fit(rows, seed, augmented):
    torch.manual_seed(seed)
    actors = Counter(row.actor for row in rows)
    # Temper each reader's share while preserving more support for readers with more takes.
    weights = torch.tensor([1 / np.sqrt(actors[row.actor]) for row in rows], dtype=torch.float32)
    state = []
    residuals = []
    for row in rows:
        stock, native = center(row.stock[:, row.supported]), center(row.native[:, row.supported])
        state.append(torch.cat((stock, native)) if augmented else stock)
        residuals.append(center(row.measured[:, row.supported]) - stock)
    samples = torch.cat(state, dim=-1)
    delta = torch.cat(residuals, dim=-1)
    model = SameTakeResidual(samples.mean(1)[None, :, None], samples.std(1).clamp_min(.1)[None, :, None],
                             delta.median(1).values[None, :, None],
                             delta.abs().quantile(.90, dim=1).clamp_min(.1)[None, :, None])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(UPDATES):
        indices = torch.multinomial(weights, 10, replacement=True)
        mel, native, measured, supported = batch([rows[index] for index in indices])
        modeled = model(mel, native if augmented else None)
        # Keep the correction smooth within the original supported speech clock.
        time_support = supported[..., 1:] & supported[..., :-1]
        roughness = ((modeled - mel).diff(dim=-1).abs().mean(1) * time_support).sum() / supported.sum()
        loss = error(modeled, measured, supported) + .025 * roughness
        if not loss.isfinite():
            raise ValueError("The paired correction produced a nonfinite loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def score(model, rows, augmented):
    result = {key: [] for key in ("stock", "constant", "learned")}
    for row in rows:
        mel, native, measured, supported = batch([row])
        state = native if augmented else None
        learned = model(mel, state)
        if model(mel, state, 0.) is not mel:
            raise ValueError("Zero-strength stock identity changed")
        torch.testing.assert_close(learned.mean(1), mel.mean(1), atol=2e-6, rtol=1e-6)
        cut = max(1, mel.shape[-1] // 2)
        partial = model(mel[..., :cut], native[..., :cut] if augmented else None)
        torch.testing.assert_close(learned[..., :cut], partial, atol=2e-6, rtol=1e-5)
        for key, features in (("stock", mel), ("constant", mel + center(model.prior)), ("learned", learned)):
            result[key].append(float(error(features, measured, supported)))
    return {key: float(np.mean(values)) for key, values in result.items()}


def run(args):
    torch.set_num_threads(2)
    seed, takes = input_rows(args.root, args.extended, args.ears)
    whispered = [row for row in takes if row.role == "whisper"]
    args.out.mkdir(mode=0o700)
    actors = sorted({row.actor for row in whispered})
    fits = {}
    folds = {}
    for actor in actors:
        held = [row for row in whispered if row.actor == actor]
        reserved_text = {row.script for row in held}
        train = [row for row in whispered if row.actor != actor and row.script not in reserved_text]
        inventory = tuple(row.key for row in train)
        if inventory not in fits:
            fits[inventory] = {arm: fit(train, seed, arm == "joint") for arm in ("mel_only", "joint")}
        models = fits[inventory]
        parts = {arm: score(model, held, arm == "joint") for arm, model in models.items()}
        weights = {}
        for arm, model in models.items():
            path = args.out / f"{actor}-{arm}.safetensors"
            save_file(model.state_dict(), path, metadata={"purpose": "same-take codec diagnostic"})
            weights[arm] = {"file": path.name, "sha256": digest(path)}
        folds[actor] = {"training_takes": [row.key for row in train], "held_takes": [row.key for row in held],
                        "supported_frames": sum(int(row.supported.sum()) for row in held),
                        "metrics": parts, "diagnostic_weights": weights,
                        "joint_better": parts["joint"]["learned"] < min(parts["joint"]["constant"],
                                                                       parts["joint"]["stock"],
                                                                       parts["mel_only"]["learned"])}
        print(f"Finished same-take fitting folds {len(folds)}/{len(actors)}", flush=True)
    write_json(args.out / "fit.json", {
        "scope": "Actor and transcript disjoint same-take fitting on original whisper codes",
        "seed": seed, "updates_per_fit": UPDATES, "whispered_takes": len(whispered),
        "neutral_inputs": len(takes) - len(whispered), "folds": folds,
        "joint_passed": all(row["joint_better"] for row in folds.values()),
        "exported_for_deployment": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--ears", nargs=2, required=True, type=Path)
    run(parser.parse_args())
