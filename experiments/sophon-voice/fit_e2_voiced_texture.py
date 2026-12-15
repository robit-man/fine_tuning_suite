"""Train a causal residual on native E2 mels against paired human speech."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from random import Random

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import read_pinned, write_json
from fit_e2_reference_residual import code_conditioning, load_frozen_decoder, render_codes, write_waveform
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.audit import _verified_sources


class MelResidual(nn.Module):
    def __init__(self, bound):
        super().__init__()
        self.bound = bound
        self.features = nn.Conv1d(80, 32, 3)
        self.output = nn.Conv1d(32, 80, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel, strength=1.):
        if strength == 0.:
            return mel
        history = F.pad((mel + 6.) / 4., (2, 0), mode="replicate")
        change = self.output(F.silu(self.features(history))).tanh() * self.bound
        return mel + strength * change


@dataclass
class Example:
    row: dict
    base: torch.Tensor
    target: torch.Tensor
    pitch: torch.Tensor
    voiced: torch.Tensor
    onset: torch.Tensor


def validate_panel(panel):
    folds = {name: [row for row in panel["rows"] if row["split"] == name] for name in ("train", "dev")}
    if not all(folds.values()) or sum(map(len, folds.values())) != len(panel["rows"]):
        raise ValueError("Input requires known train and development splits")
    if len(panel["rows"]) != len({row["id"] for row in panel["rows"]}):
        raise ValueError("A target can appear only once")
    for rows in folds.values():
        for row in rows:
            reference = row["reference_clip"]
            if (row["speaker"] != reference["speaker"] or row["session"] == reference["session"]
                    or row["words_sha256"] == reference["words_sha256"] or row["split"] != reference["split"]):
                raise ValueError("Require same-speaker enrollment from another chapter with different words")
    for key in ("speaker", "words_sha256", "source_sha256"):
        train, dev = ({item[key] for row in rows for item in (row, row["reference_clip"])} for rows in folds.values())
        if train & dev:
            raise ValueError(f"Training and development share {key}")
    return folds


def features(row):
    path = Path(row["features"])
    verify(path, row["features_sha256"])
    return load_file(path, device="cuda")


def pitch(hift, mel):
    return hift.f0_predictor(mel.double(), finalize=True).float()


@torch.no_grad()
def prepare(row, stack):
    adapter, decoder, speaker, hift, _, stream_type, prompt_cache, _ = stack
    ref = features(row["reference_clip"])
    target_features = features(row)
    base_mu, target, _ = code_conditioning(target_features, adapter)
    prompt_mu, prompt_mel, _ = code_conditioning(ref, adapter)
    prompt_cache.clear()
    voice = speaker(F.normalize(ref["embedding"].float(), dim=-1))
    stream = stream_type(decoder, prompt_mu, prompt_mel, voice, ch=16, left=12, nt=2, cfg=0)
    base = render_codes(stream, base_mu)
    truth = pitch(hift, target)
    voiced = (truth >= 75.) & (truth <= 500.)
    energy = torch.logsumexp(target, dim=1)
    newly_voiced = voiced[:, 1:] & ~voiced[:, :-1]
    onset = newly_voiced | (energy.diff(dim=-1) > .7)
    if base.shape != target.shape or base.shape[-1] != truth.shape[-1] or int(voiced.sum()) < 5:
        raise ValueError(f"Mismatched native mel clock or insufficient reference pitch in {row['id']}")
    return Example(row, base, target, 12 * truth.clamp_min(50.).log2(), voiced, onset)


def measurements(hift, mel, example):
    voiced = example.voiced
    log_pitch = 12 * pitch(hift, mel).clamp_min(50.).log2()
    motion_mask = voiced[..., 1:] & voiced[..., :-1]
    motion_error = (log_pitch.diff(dim=-1) - example.pitch.diff(dim=-1)).abs()
    protected = (~voiced).unsqueeze(1).expand_as(mel)
    motion_count = motion_mask.sum().clamp_min(1)
    protected_count = protected.sum().clamp_min(1)
    # Match the brief reference spectral rise instead of damping all consonants.
    upper_motion = (mel[:, 48:] - example.target[:, 48:]).diff(dim=-1).abs().mean(dim=1)
    onset_motion = upper_motion[example.onset].sum() / example.onset.sum().clamp_min(1)
    return {"mel_mae": (mel - example.target).abs().mean(),
            "pitch_mae_st": (log_pitch - example.pitch).abs()[voiced].mean(),
            "pitch_motion_mae_st": motion_error[motion_mask].sum() / motion_count,
            "onset_upper_mel_motion_mae": onset_motion,
            "protected_mel_delta": (mel - example.base).abs()[protected].sum() / protected_count}


def train(args, hift, examples, name, pitch_weight, onset_weight):
    torch.manual_seed(args.seed)
    model = MelResidual(args.bound).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate)
    for epoch in range(args.epochs):
        order = list(examples)
        Random(args.seed + epoch).shuffle(order)
        for index, example in enumerate(order, 1):
            optimizer.zero_grad(set_to_none=True)
            mel = model(example.base)
            value = measurements(hift, mel, example)
            loss = value["mel_mae"] + .5 * value["protected_mel_delta"]
            loss += pitch_weight * (value["pitch_mae_st"] + value["pitch_motion_mae_st"]) / 3.
            loss += onset_weight * value["onset_upper_mel_motion_mae"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            print(f"train {name} {epoch * len(order) + index}/{args.epochs * len(order)} loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.no_grad()
def evaluate(args, models, hift, examples):
    rows = []
    for index, example in enumerate(examples, 1):
        row = example.row
        settings = {"stock": example.base}
        for name, model in models.items():
            if not torch.equal(model(example.base, 0.), example.base):
                raise RuntimeError("Zero strength changed native mel")
            settings[name] = model(example.base)
            settings[f"{name}-half"] = model(example.base, .5)
        comparisons = {}
        for name, mel in settings.items():
            waveform_path = args.out / f"{row['id']}-{name}.wav"
            torch.cuda.manual_seed(args.seed + index)
            audio, _ = hift.inference(mel, finalize=True)
            comparisons[name] = {**write_waveform(waveform_path, audio, mel.shape[-1]),
                                 **{key: value.item() for key, value in measurements(hift, mel, example).items()}}
        rows.append({"id": row["id"], "speaker": row["speaker"], "reference": row["text"], "source": row["source"],
                     "source_samples": row["source_samples"], "source_sha256": row["source_sha256"], "arms": comparisons})
        print(f"dev {index}/{len(examples)} {row['id']}", flush=True)
    return rows


def run(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    folds = validate_panel(panel)
    audit = read_pinned(args.audit, args.audit_sha256)
    args.upstream_revision = audit["source_revision"]
    if (_verified_sources(args.upstream, args.upstream_revision) != audit["upstream_sources"]
            or args.snapshot.name != audit["model"]["revision"]):
        raise ValueError("Fit requires the pinned original acoustic source and model revision")
    for name in ("e2/config.json", "e2/model.safetensors", "e2/hift.safetensors"):
        verify(args.snapshot / name, audit["assets"][name]["sha256"])
    for rows in folds.values():
        for row in rows:
            verify(Path(row["source"]), row["source_sha256"])
            if abs(row["mel_frames"] * HOP - row["source_samples"]) >= HOP:
                raise ValueError("The human audio and measured mel clocks must agree within one frame")
    stack = load_frozen_decoder(args)
    hift = stack[3]
    hift.f0_predictor.to(torch.float64)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    prepared = {}
    for name, rows in folds.items():
        prepared[name] = []
        for index, row in enumerate(rows, 1):
            prepared[name].append(prepare(row, stack))
            print(f"prepare {name} {index}/{len(rows)} {row['id']}", flush=True)
    models, weights = {}, {}
    for name, pitch_weight, onset_weight in (("spectral", 0., 0.), ("contour-and-onsets", .35, .30)):
        model = train(args, hift, prepared["train"], name, pitch_weight, onset_weight)
        path = args.out / f"{name}.safetensors"
        save_file({key: value.cpu() for key, value in model.state_dict().items()}, path)
        weights[name] = {"file": path.name, "sha256": sha256(path), "pitch_loss_weight": pitch_weight,
                         "onset_loss_weight": onset_weight}
        models[name] = model
    write_json(args.out / "fit.json", {"scope": "Shared causal acoustic prediction from native code-only E2 mels.",
                                       "source_revision": args.upstream_revision, "panel_sha256": args.panel_sha256,
                                       "audit_sha256": args.audit_sha256, "sample_rate": SAMPLE_RATE,
                                       "bound": args.bound, "rate": args.rate, "epochs": args.epochs,
                                       "seed": args.seed, "weights": weights,
                                       "cohorts": {name: {"takes": len(rows), "speakers": len({r['speaker'] for r in rows})}
                                                   for name, rows in folds.items()}})
    write_json(args.out / "development.json", evaluate(args, models, hift, prepared["dev"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("panel", "audit", "snapshot", "upstream", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("panel-sha256", "audit-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument("--seed", type=int, default=20261215)
    cli.add_argument("--rate", type=float, default=.001)
    cli.add_argument("--bound", type=float, default=.65)
    args = cli.parse_args()
    if not 0. < args.bound <= 1. or args.rate <= 0. or args.epochs < 1:
        cli.error("Use positive epochs and rate and a bounded log-mel residual")
    run(args)
