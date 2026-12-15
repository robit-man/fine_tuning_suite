"""Train against a frozen multilingual speech representation without ASR transcripts."""

from argparse import ArgumentParser
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned, write_json
from torch.nn import functional as F


def verify_plan(plan, snapshot, initializer, panel, prior):
    if (
        plan["model"] != "facebook/w2v-bert-2.0"
        or plan["revision"] != snapshot.name
        or plan["panel_sha256"] != panel
        or plan["initializer_sha256"] != initializer
        or plan["attack_prior_sha256"] != prior
        or plan["layers"] != [8, 16]
        or plan["weight"] != 0.6
    ):
        raise ValueError("Content plan does not describe this experiment")
    required = {"config.json", "model.safetensors", "preprocessor_config.json"}
    if plan["files"].keys() != required or any(digest(snapshot / name) != plan["files"][name] for name in required):
        raise ValueError("Changed W2V-BERT encoder or frontend")


def filterbank(audio, window, filters):
    """16 kHz audio to paired, normalized 80-bin frames. Preserve gradients to samples."""
    if audio.ndim != 2 or audio.shape[-1] < 560 or window.shape != (400,) or filters.shape != (257, 80):
        raise ValueError("Expected full filterbank frames and pinned analysis filters")
    frames = (audio.double() * 32768).unfold(-1, 400, 160)
    frames = frames - frames.mean(-1, keepdim=True)
    emphasized = torch.cat((0.03 * frames[..., :1], frames[..., 1:] - 0.97 * frames[..., :-1]), dim=-1)
    spectrum = torch.fft.rfft(emphasized * window, n=512).to(torch.complex64)
    power = spectrum.to(torch.complex128).abs().square()
    bank = (power @ filters).clamp_min(1.192092955078125e-7).log().float()
    normalized = (bank - bank.mean(1, keepdim=True)) * torch.rsqrt(bank.var(1, correction=1, keepdim=True) + 1e-7)
    if normalized.shape[1] % 2:
        normalized = F.pad(normalized, (0, 0, 0, 1), value=1.0)
    return normalized.reshape(audio.shape[0], -1, 160)


def distance(estimate, reference):
    """Penalize drift both over the utterance and on brief consonants."""
    if estimate.shape != reference.shape or estimate.ndim != 4 or reference.requires_grad:
        raise ValueError("Expected matching layers, batch, time and channels with a fixed target")
    errors = 1 - F.cosine_similarity(estimate.float(), reference.float(), dim=-1)
    tail = errors.topk(max(1, errors.shape[-1] // 10), dim=-1).values
    return 0.75 * errors.mean() + 0.25 * tail.mean()


class SpeechContent:
    def __init__(self, snapshot, plan, device):
        from torchaudio.transforms import Resample
        from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

        self.extractor = SeamlessM4TFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
        self.window = torch.as_tensor(self.extractor.window, dtype=torch.float64, device=device)
        self.filters = torch.as_tensor(self.extractor.mel_filters, dtype=torch.float64, device=device)
        self.downsample = Resample(24000, 16000).to(device)
        self.layers = plan["layers"]
        self.weight = plan["weight"]
        self.model = (
            Wav2Vec2BertModel.from_pretrained(
                snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.targets = {}
        self.losses = []

    def features(self, pcm):
        features = filterbank(self.downsample(pcm), self.window, self.filters)
        response = self.model(input_features=features, output_hidden_states=True)
        return torch.stack([response.hidden_states[i] for i in self.layers])

    @torch.no_grad()
    def check_frontend(self, pcm):
        audio = self.downsample(pcm)
        ref = self.extractor(audio[0].cpu().numpy(), sampling_rate=16000, return_tensors="pt")
        if not ref.attention_mask.all():
            raise ValueError("Expected a complete native speech clock")
        features = filterbank(audio, self.window, self.filters).cpu()
        torch.testing.assert_close(features, ref.input_features, atol=2e-5, rtol=1e-5)
        return float((features - ref.input_features).abs().max())

    @torch.no_grad()
    def remember(self, key, width, pcm):
        if (key, width) in self.targets:
            raise ValueError("Repeated content target")
        self.targets[key, width] = self.features(pcm)

    def loss(self, key, width, pcm):
        result = distance(self.features(pcm), self.targets[key, width])
        self.losses.append(float(result.detach()))
        return self.weight * result


def verify(args):
    from audit_chunk_seams import pcm16

    torch.set_num_threads(3)
    plan = read_pinned(args.plan, args.plan_sha256)
    init = read_pinned(args.fit, plan["initializer_sha256"])
    verify_plan(plan, args.encoder, digest(args.fit), init["panel_sha256"], digest(args.prior))
    ids = {r["id"] for r in read_pinned(args.panel, init["panel_sha256"])["rows"] if r["split"] == "train"}
    stock = read_pinned(args.stock, init["stock_sha256"])
    encoder = SpeechContent(args.encoder, plan, "cpu")
    results = []
    for row in stock["rows"]:
        if row["id"] not in ids:
            continue
        pcm = torch.from_numpy(pcm16(args.stock.parent / row["file"], row["sha256"])).float()[None]
        error = encoder.check_frontend(pcm)
        if not results:
            with torch.no_grad():
                reference = encoder.features(pcm)
            x = pcm.roll(2400, dims=-1).requires_grad_()
            loss = distance(encoder.features(x), reference)
            (grad,) = torch.autograd.grad(loss, x)
            if not (
                loss > 0
                and grad.isfinite().all()
                and grad.abs().sum() > 0
                and not any(p.requires_grad for p in encoder.model.parameters())
            ):
                raise ValueError("Expected nonzero finite audio gradients through a frozen encoder")
            check = {"sample_shift": 2400, "distance": loss.item(), "gradient_norm": grad.norm().item()}
        results.append({"id": row["id"], "width": row["width"], "max_error": error})
        print(f"{len(results)}/{init['train_pairs']} {row['id']} {error:.6g}", flush=True)
    if (
        not results
        or len(results) != init["train_pairs"]
        or {(r["id"], r["width"]) for r in results} != {(k, w) for k in ids for w in (16, 20)}
    ):
        raise ValueError("Check every training pair")
    write_json(
        args.out,
        {"plan_sha256": args.plan_sha256, "stock_sha256": init["stock_sha256"], "check": check, "rows": results},
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "encoder", "panel", "stock", "fit", "prior", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    verify(cli.parse_args())
