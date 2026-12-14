"""Fit a causal mel residual from independently aligned, same-actor speech pairs."""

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
from hift_reference_oracle import HOP, SAMPLE_RATE
from join_icsi_breath_codec_targets import full_frames


HOP_SECONDS = HOP / SAMPLE_RATE
CONTEXT = 5
UPDATES = 120


@dataclass
class Pair:
    identity: str
    actor: str
    script: str
    stock: torch.Tensor
    target: torch.Tensor
    code_whisper: torch.Tensor
    supported: torch.Tensor


class MelResidual(nn.Module):
    def __init__(self, center, spread, bound, prior):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("spread", spread)
        self.register_buffer("bound", bound)
        self.register_buffer("prior", prior)
        channels = center.numel()
        self.input = nn.Conv1d(channels, 64, CONTEXT)
        self.output = nn.Conv1d(64, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def residual(self, mel):
        normalized = ((mel - self.center) / self.spread).clamp(-5, 5)
        context = F.pad(normalized, (CONTEXT - 1, 0), mode="replicate")
        delta = self.prior + self.output(F.silu(self.input(context)))
        return torch.maximum(torch.minimum(delta, self.bound), -self.bound)

    def forward(self, mel, strength):
        if strength == 0:
            return mel
        return mel + strength * self.residual(mel)


def verified_file(root, filename, checksum):
    path = (root / filename).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or digest(path) != checksum:
        raise ValueError(f"Unverified decoder or frontend evidence for {filename}")
    return path


def load_mels(root, row):
    code = load_file(verified_file(root, row["e2_targets"], row["e2_targets_sha256"]))
    feature = load_file(verified_file(root, row["feature"], row["feature_sha256"]))
    stock = code["code_only_mel"][0]
    measured = feature["speech_feat"][0].T
    if stock.shape != measured.shape or not torch.isfinite(torch.stack((stock, measured))).all():
        raise ValueError(f"Incompatible original mel clocks for {row['id']}")
    return stock.float(), measured.float()


def aligned_words(anchors, neutral_count, whisper_count):
    neutral_frames = np.full(neutral_count, -1, dtype=np.int64)
    whisper_clock = np.zeros(neutral_count)
    for word in anchors:
        neutral, whisper = ([word[style]["start_s"], word[style]["end_s"]]
                            for style in ("neutral", "directed"))
        active = np.flatnonzero(full_frames(neutral, 0, neutral_count, HOP_SECONDS))
        donor = np.flatnonzero(full_frames(whisper, 0, whisper_count, HOP_SECONDS))
        if not len(active) or not len(donor):
            continue
        if np.any(neutral_frames[active] != -1):
            raise ValueError("Admitted same-word spans overlap")
        fraction = ((active + .5) * HOP_SECONDS - neutral[0]) / (neutral[1] - neutral[0])
        frames = (whisper[0] + fraction * (whisper[1] - whisper[0])) / HOP_SECONDS - .5
        whisper_clock[active] = np.clip(frames, donor[0], donor[-1])
        neutral_frames[active] = word["word_index"]
    return torch.from_numpy(neutral_frames), torch.from_numpy(whisper_clock)


def load_pairs(root, render_hash):
    render = read_pinned(root / "rendered.json", render_hash)
    spec = read_pinned(root / "registration.json", render["registration_sha256"])
    if spec["assets"]["voice_sha256"] != render["voice_sha256"]:
        raise ValueError("The paired original Talker used a different conditioning voice")
    captures = {row["id"]: row for row in render["rows"]}
    admitted = {}
    for bank in spec["sources"]:
        pin = bank["admission"]
        decision = read_pinned(Path(pin["path"]), pin["sha256"])
        if decision["split"] != "train":
            raise ValueError("Pair supervision requires fitting-source evidence")
        admitted[bank["bank"]] = {row["id"]: row for row in decision["rows"]}
    if len(captures) != len(render["rows"]) or len(captures) != 2 * len(spec["pairs"]):
        raise ValueError("The capture has a missing or repeated source")
    scripts = Counter(row["script"] for row in spec["pairs"])
    if any(count != 1 for count in scripts.values()):
        raise ValueError("Duplicate transcripts would leak between actor folds")
    pairs = []
    for index, item in enumerate(spec["pairs"], 1):
        key = item["id"]
        bank = item["bank"]
        source = admitted[bank][key.removeprefix(f"{bank}-")]
        neutral = captures[f"{key}-neutral"]
        whisper = captures[f"{key}-whisper"]
        if (source["actor"] != item["actor"] or source["text_sha256"] != item["script"]
                or neutral["source"]["sha256"] != source["neutral"]["sha256"]
                or whisper["source"]["sha256"] != source["directed"]["sha256"]):
            raise ValueError(f"Admitted paired recording changed for {key}")
        stock, measured = load_mels(root, neutral)
        code_whisper, human_whisper = load_mels(root, whisper)
        words, clock = aligned_words(source["word_anchors"], stock.shape[-1], code_whisper.shape[-1])
        lower, upper = clock.floor().long(), clock.ceil().long()
        fraction = (clock - lower).float()
        measured_whisper = torch.lerp(human_whisper[:, lower], human_whisper[:, upper], fraction)
        native_whisper = torch.lerp(code_whisper[:, lower], code_whisper[:, upper], fraction)
        supported = words >= 0
        if not supported.any():
            raise ValueError(f"No whole aligned native mel frames for {key}")
        # Transfer only the within-actor mel difference to the fixed native voice.
        target = torch.where(supported, stock + (measured_whisper - measured), stock)
        pairs.append(Pair(key, item["actor"], item["script"], stock, target, native_whisper, supported))
        print(f"Paired mel targets {index}/{len(spec['pairs'])}", flush=True)
    return spec["seed"], pairs


def batch(rows):
    length = max(row.stock.shape[-1] for row in rows)
    values = [torch.stack([F.pad(getattr(row, attr), (0, length - row.stock.shape[-1]))
                           for row in rows]) for attr in ("stock", "target", "supported", "code_whisper")]
    return values


def mel_error(output, target, supported):
    error = (output - target).abs().mean(1) * supported
    return (error.sum(1) / supported.sum(1)).mean()


def fit(rows, seed, label):
    torch.manual_seed(seed)
    frames = torch.cat([row.stock[:, row.supported] for row in rows], dim=1)
    deltas = torch.cat([(row.target - row.stock)[:, row.supported] for row in rows], dim=1)
    model = MelResidual(frames.mean(1)[None, :, None], frames.std(1).clamp_min(.1)[None, :, None],
                        deltas.abs().quantile(.99, dim=1).clamp_min(.1)[None, :, None],
                        deltas.median(1).values[None, :, None])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for step in range(1, UPDATES + 1):
        selected = torch.randperm(len(rows))[:12]
        stock, target, supported, _ = batch([rows[i] for i in selected])
        correction = model.residual(stock)
        loss = mel_error(stock + correction, target, supported) + .01 * (
            correction.diff(dim=-1).abs() * (supported[:, None, 1:] & supported[:, None, :-1])
        ).sum() / (stock.shape[1] * supported.sum())
        if not loss.isfinite():
            raise ValueError("Non-finite paired mel fit")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 30 == 0:
            print(f"{label} update {step}/{UPDATES}, loss {loss.item():.6f}", flush=True)
    return model.eval()


@torch.no_grad()
def compare(model, rows):
    stock, target, supported, code_whisper = batch(rows)
    learned = model(stock, 1.)
    if not torch.equal(model(stock, 0.), stock):
        raise ValueError("Zero strength changed stock frames")
    # The held-out packet and its prefix must produce the same earlier frames.
    for cut in (1, CONTEXT, stock.shape[-1] // 2):
        torch.testing.assert_close(model(stock[..., :cut], 1.), learned[..., :cut], atol=2e-6, rtol=1e-5)
    options = {"stock": stock, "code_whisper": code_whisper, "constant": stock + model.prior, "learned": learned}
    return {name: float(mel_error(value, target, supported)) for name, value in options.items()}


def run(root, render_hash, output):
    seed, rows = load_pairs(root, render_hash)
    actors = sorted({row.actor for row in rows})
    if len(actors) < 2:
        raise ValueError("Cross-actor validation requires at least two admitted actors")
    output.mkdir(mode=0o700)
    folds = {}
    for actor in actors:
        training = [row for row in rows if row.actor != actor]
        validation = [row for row in rows if row.actor == actor]
        scores = compare(fit(training, seed, actor), validation)
        folds[actor] = {
            "training_pairs": len(training), "validation_pairs": len(validation),
            "supported_frames": sum(int(row.supported.sum()) for row in validation),
            "mel_mae": scores,
            "passed": scores["learned"] < min(scores["constant"], scores["stock"], scores["code_whisper"]),
        }
    passed = all(fold["passed"] for fold in folds.values())
    checkpoint = None
    if passed:
        model = fit(rows, seed, "all fitting actors")
        path = output / "model.safetensors"
        save_file(model.state_dict(), path)
        checkpoint = {"file": path.name, "sha256": digest(path)}
    write_json(output / "fit.json", {
        "scope": "Cross-actor mel target fit within the fitting corpus",
        "render_sha256": render_hash, "mel_hop_seconds": HOP_SECONDS, "frames_of_context": CONTEXT,
        "updates_per_fit": UPDATES, "pairs": len(rows), "seed": seed, "folds": folds,
        "source": [{"id": row.identity, "actor": row.actor, "script": row.script,
                    "stock_frames": row.stock.shape[-1], "supported_frames": int(row.supported.sum())}
                   for row in rows],
        "fit_passed": passed, "checkpoint": checkpoint,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.render_sha256, args.out)
