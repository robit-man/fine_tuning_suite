"""Build broader fitting-only causal terminal decoder pairs from archived native speech."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import observe_mel
from probe_native_causal_decoder_batches import read_pcm, render
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def register(args):
    reserved = load(args.reserved / "registration.json")
    excluded = {tuple(words(row["text"])) for row in reserved["rows"]}
    taken, rows, sources = set(), [], {}
    for index, archive in enumerate(args.source):
        original = load(archive / "registration.json")
        if "training speech" not in original["scope"]:
            raise ValueError("Expansion requires an explicitly registered training-only human source")
        text_by_id = {row["case"].replace("_", "-"): row["text_normalized"] for row in original["cases"]}
        capture = load(archive / "native/summary.json")
        identity = load(archive / "native/source.json")
        if (identity["arm"] != "stock" or capture["completed"] != capture["replay_exact"]
                or capture["completed"] != capture["planned"]):
            raise ValueError("Expansion requires complete exact stock Talker source captures")
        sources[str(index)] = {"root": str(archive), "scope": original["scope"],
                               "registration_sha256": digest(archive / "registration.json"),
                               "source_sha256": digest(archive / "native/source.json"),
                               "capture_sha256": digest(archive / "native/summary.json")}
        for row in capture["rows"]:
            if row["tagged_text"] != text_by_id[row["id"]]:
                raise ValueError("Training script text differs from native capture")
            normalized = tuple(words(row["tagged_text"]))
            if normalized in excluded or normalized in taken:
                continue
            taken.add(normalized)
            rows.append({"id": f'context-{index}-{row["id"]}', "native_id": row["id"], "archive": str(index),
                         "family": sha256(" ".join(normalized).encode()).hexdigest(), "partition": "fit",
                         "text": row["tagged_text"], "waveform_sha256": row["waveform_sha256"],
                         "latent_sha256": row["latent_sha256"]})
    write_json(args.out / "registration.json", {"scope": "Additional native fixed-frame terminal rehearsal pairs from explicitly registered training-only contextual speech. Existing fitting, internal and separate scripts excluded by normalized text; every new output stays in fitting.",
               "previous_registration_sha256": digest(args.reserved / "registration.json"), "sources": sources, "rows": rows})


def capture(args):
    registered = load(args.root / "registration.json")
    identities, captures = {}, {}
    for key, item in registered["sources"].items():
        source = Path(item["root"]) / "native"
        identities[key] = read_pinned(source / "source.json", item["source_sha256"])
        catalog = read_pinned(source / "summary.json", item["capture_sha256"])
        captures[key] = {row["id"]: row for row in catalog["rows"]}
    identity = next(iter(identities.values()))
    if any(not all(other[name] == identity[name] for name in ("audit_sha256", "voice_sha256", "upstream_commit")) for other in identities.values()):
        raise ValueError("Native training sources use different model provenance")
    # The acoustic renderer remains identical. Compact original Talker storage
    # reduces memory overhead while saved native frames are provided explicitly.
    engine, core = load_audited_engine(args, {**identity, "weight_storage": "host_embeddings_native_graph_precision"})
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu, "memory_mib": args.memory_mib})
    native_batch = engine.EN._hift_batch
    results = []
    for case in registered["rows"]:
        root = Path(registered["sources"][case["archive"]]["root"]) / "native"
        name = case["native_id"]
        entry = captures[case["archive"]][name]
        wav, latent = root / f"{name}.wav", root / f"{name}.safetensors"
        if digest(wav) != case["waveform_sha256"] or digest(latent) != case["latent_sha256"]:
            raise ValueError("Native expanded training input changed")
        expected = read_pcm(wav)
        frames = load_file(latent, device="cuda")["frames"]
        takes = {}
        for arm in ("stock", "hift-serial", "causal-both"):
            mels, batches = [], []
            engine.EN._hift_batch = observe_mel(native_batch, mels, vocoder_batches=batches)
            try:
                pcm = render(engine, core, frames, entry, arm)
            finally:
                engine.EN._hift_batch = native_batch
            if len(pcm) != len(expected) or (arm == "stock" and pcm != expected):
                raise ValueError(f'Expanded source replay mismatch: {case["id"]} {arm}')
            mel, = mels
            filename = f'{case["id"]}-{arm}'
            path = args.out / (filename + ".wav")
            _wav(path, pcm)
            feature = args.out / (filename + ".npy")
            np.save(feature, mel, allow_pickle=False)
            takes[arm] = {"file": str(path), "sha256": digest(path), "samples": len(pcm) // 2,
                          "mel": str(feature), "mel_sha256": digest(feature), "mel_shape": list(mel.shape), "vocoder_batches": batches,
                          "stock_exact": pcm == expected}
            print(f'render {case["id"]} {arm}', flush=True)
        results.append({**case, "source_path": str(wav), "takes": takes})
    write_json(args.out / "summary.json", {"scope": "Training-only contextual native decoder source pairs, exact original stock and preserved chronological HiFT for both candidate mel teachers.",
               "registration_sha256": digest(args.root / "registration.json"), "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "capture"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reserved", type=Path)
    parser.add_argument("--source", type=Path, action="append")
    for name in ("root", "audit", "model", "upstream"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--gpu")
    parser.add_argument("--memory-mib", type=int)
    args = parser.parse_args()
    if args.phase == "register":
        register(args)
    else:
        with torch.inference_mode():
            capture(args)
