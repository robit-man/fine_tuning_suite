"""Run the pinned original Talker with lab-scoped, validated clone prompts."""

from argparse import ArgumentParser
from collections.abc import Mapping
import json
import os
from pathlib import Path
import re

import torch

from training_suite.sophon_voice_profiles import VoicePrompt, _launch
from training_suite.training.sophon_voice.audit import _verified_sources, sha256, verify_speech_assets


VOICE_ID = re.compile(r"v[0-9a-f]{24}")


class PrivateVoices(Mapping):
    def __init__(self, root):
        self.root = root.resolve()
        if not self.root.is_dir() or self.root.stat().st_mode & 0o077:
            raise ValueError("The clone profile directory must be private")

    def __iter__(self):
        return (file.stem for file in self.root.glob("v*.safetensors") if VOICE_ID.fullmatch(file.stem))

    def __len__(self):
        return sum(1 for _ in self)

    def __getitem__(self, name):
        if not VOICE_ID.fullmatch(name):
            raise KeyError(name)
        try:
            payload = (self.root / f"{name}.safetensors").read_bytes()
        except FileNotFoundError:
            raise KeyError(name) from None
        return VoicePrompt.from_baked_payload(payload)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("upstream", "model", "profiles", "audit"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1
            or not 0 < args.memory_mib * 1024**2 <= torch.cuda.get_device_properties(0).total_memory):
        parser.error("The lab Talker requires its negotiated GPU and memory budget")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    if sha256(args.audit) != args.audit_sha256:
        parser.error("Original native audit digest changed")
    audit = json.loads(args.audit.read_text())
    upstream, model = args.upstream.resolve(), args.model.resolve()
    if _verified_sources(upstream, audit["source_revision"]) != audit["upstream_sources"]:
        parser.error("Original Talker source changed")
    verify_speech_assets(model, audit)
    os.environ.update(S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0", S220_AD_GRAPH="0",
                      S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0", E2V2_KVC="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    _launch(upstream / "sophon_expressive", model, PrivateVoices(args.profiles), args.port)


if __name__ == "__main__":
    main()
