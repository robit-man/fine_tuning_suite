"""Train a small CPU-only digit recognizer on checked native Talker word spans."""

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn

ALPHABET = "0123456789+.-"
RATE = 16000
HOP = 160
FREQUENCY = 512
WINDOW = torch.hann_window(FREQUENCY)
MEL = 700 * (10 ** (np.linspace(2595 * np.log10(1 + 60 / 700), 2595 * np.log10(1 + 7600 / 700), 42) / 2595) - 1)
HERTZ = np.arange(FREQUENCY // 2 + 1) * RATE / FREQUENCY
FILTERS = torch.from_numpy(np.stack([
    np.maximum(0.0, np.minimum((HERTZ - low) / (mid - low), (high - HERTZ) / (high - mid)))
    for low, mid, high in zip(MEL, MEL[1:], MEL[2:])
]).astype(np.float32))


def encode(waveforms):
    signal = nn.utils.rnn.pad_sequence([torch.from_numpy(pcm) for pcm in waveforms], batch_first=True)
    stft = torch.stft(signal, FREQUENCY, HOP, window=WINDOW, return_complex=True)
    power = (stft.abs().square() / FREQUENCY).clamp_min(1e-9)
    bands = torch.log1p(220 * (FILTERS @ power))
    return bands, torch.tensor([len(pcm) // HOP + 1 for pcm in waveforms])


class DigitRecognizer(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv1d(40, 40, 5, padding=2), nn.GELU(),
            nn.Conv1d(40, 48, 5, padding=4, dilation=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=8, dilation=4), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=16, dilation=8), nn.GELU(),
            nn.Conv1d(48, len(ALPHABET) + 1, 1),
        )


def decode(logits, lengths):
    symbols = logits.argmax(dim=1).tolist()
    return ["".join(ALPHABET[key - 1] for key, _ in groupby(row[:length]) if key)
            for row, length in zip(symbols, lengths.tolist())]


def load_units(root):
    manifest = json.loads((root / "units.json").read_text())
    sound = {}
    for symbol in ALPHABET:
        sound[symbol] = []
        for item in manifest[symbol]:
            with wave.open(str(root / item["path"]), "rb") as wav:
                if wav.getframerate() != 24000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise ValueError("The native word fixtures must be 24 kHz mono PCM16.")
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
            sound[symbol].append(resample_poly(pcm, 2, 3))
        if len(sound[symbol]) != 2:
            raise ValueError(f"{symbol!r} needs exactly two separately recorded contexts.")
    return sound


def load_corpus(root):
    corpus = []
    for line in (root / "admission.jsonl").read_text().splitlines():
        case = json.loads(line)
        if not case["admitted"]:
            continue
        with wave.open(str(root / case["file"]), "rb") as wav:
            if wav.getframerate() != 24000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError("The admitted speech must be 24 kHz mono PCM16.")
            raw = wav.readframes(wav.getnframes())
        if hashlib.sha256(raw).hexdigest() != case["sha256"]:
            raise ValueError("An admitted recording changed")
        pcm = resample_poly(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768, 2, 3)
        corpus.append((case["value"], pcm))
    if len(corpus) < 20 or not set("0123456789") <= set("".join(label for label, _ in corpus)):
        raise ValueError("The admitted speech must cover every digit with at least 20 utterances")
    return corpus


def phonemize(text, units, rng, context):
    parts = [np.zeros(rng.integers(900, 3500), dtype=np.float32)]
    for symbol in text:
        source = units[symbol][context]
        length = int(len(source) * rng.uniform(0.9, 1.13))
        stretched = np.interp(np.linspace(0, len(source) - 1, length), np.arange(len(source)), source)
        parts += [stretched * rng.uniform(.6, 1.5), np.zeros(rng.integers(1250, 3200), dtype=np.float32)]
    mix = np.concatenate(parts).astype(np.float32)
    delay = rng.integers(10, 110)
    mix[delay:] += mix[:-delay] * rng.uniform(-.25, .35)
    mix += rng.normal(0, rng.uniform(.0004, .005), len(mix)).astype(np.float32)
    return mix


def sample_corpus(corpus, rng):
    labels, chunks = [], []
    for _ in range(rng.integers(1, 4)):
        label, audio = corpus[rng.integers(len(corpus))]
        length = int(len(audio) * rng.uniform(.90, 1.10))
        stretched = np.interp(np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio)
        stretched *= rng.uniform(.6, 1.35)
        stretched += rng.normal(0, .0015, size=length)
        chunks.extend([stretched.astype(np.float32), np.zeros(rng.integers(1000, 3000), dtype=np.float32)])
        labels.append(label)
    return "".join(labels), np.concatenate(chunks)


def train(args):
    if args.steps < 1:
        raise ValueError("Training needs at least one step.")
    torch.manual_seed(452945)
    rng = np.random.default_rng(6382205)
    torch.set_num_threads(4)
    model = DigitRecognizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006)
    corpus = load_units(args.input)
    spoken = load_corpus(args.corpus) if args.corpus else None
    fixed = [str(row["value"]) for row in json.loads(args.cases.read_text())]
    hold_rng = np.random.default_rng(11257390)
    held = [phonemize(value, corpus, hold_rng, 1) for value in fixed]
    hold_features, hold_lengths = encode(held)
    audio = args.output / "excluded-context"
    audio.mkdir(parents=True, exist_ok=True)
    for index, pcm in enumerate(held):
        with wave.open(str(audio / f"{index:02d}.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes((32767 * pcm.clip(-1, 1)).astype("<i2").tobytes())
    loss_fn = nn.CTCLoss(zero_infinity=True)
    first_report = None
    for step in range(1, args.steps + 1):
        batch = ["".join(rng.choice(list(ALPHABET), size=rng.integers(2, 12))) for _ in range(12)]
        waves = [phonemize(value, corpus, rng, 0) for value in batch]
        if spoken:
            # Keep the second word context completely outside fitting.
            for index in range(8):
                batch[index], waves[index] = sample_corpus(spoken, rng)
        log_mels, lengths = encode(waves)
        logits = model(log_mels)
        labels = torch.tensor([ALPHABET.index(symbol) + 1 for value in batch for symbol in value])
        loss = loss_fn(logits.log_softmax(1).permute(2, 0, 1), labels, lengths,
                       torch.tensor([len(value) for value in batch]))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        if step in (1, args.steps) or step % 40 == 0:
            with torch.no_grad():
                outputs = decode(model(hold_features), hold_lengths)
            report = {"step": step, "loss": float(loss.detach()), "held_exact": sum(x == y for x, y in zip(fixed, outputs)),
                      "held_total": len(fixed), "train_context": 0, "held_context": 1}
            print(json.dumps(report), flush=True)
            if first_report is None:
                first_report = report
    # Save the registered final step. Held results cannot select the checkpoint.
    torch.save(model.state_dict(), args.output / "ctc-terminal.pt")
    (args.output / "held.json").write_text(json.dumps({"initial":first_report,"final":report,
        "cases":[{"expected":a, "decoded":b, "exact":a == b} for a,b in zip(fixed, outputs)]}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--steps", type=int, default=320)
    train(p.parse_args())
