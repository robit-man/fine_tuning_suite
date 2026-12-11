"""Generate a private per-reference prompt for the original Sophon Talker."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from training_suite.sophon_voice_profiles import VoicePrompt


def bake(reference, root, model, frontend, output):
    sys.path[:0] = [str(root), str(root / "e2e/plugin")]
    from sophon_expressive.cosyvoice_lite.prelookahead import PreLookaheadLayer
    from sophon_realtime.clone import from_clip

    torch.set_num_threads(2)
    features = from_clip(str(reference), str(frontend))
    tokens, mel, embedding = (features[name] for name in ("speech_token", "speech_feat", "embedding"))
    count = 108
    if (tokens.ndim != 2 or tokens.shape[1] < count or mel.shape[1] < 2 * count
            or embedding.shape != (1, 192) or not all(torch.isfinite(value).all() for value in features.values())
            or not 0 <= int(tokens.min()) <= int(tokens.max()) < 6561):
        raise ValueError("The voice reference does not contain enough valid native speech frames")
    lookahead = PreLookaheadLayer(in_channels=80, channels=1024, pre_lookahead_len=3).eval()
    with safe_open(model / "e2/model.safetensors", framework="pt", device="cpu") as source:
        table = source.get_tensor("adapter.emb.weight").float()
        lookahead.load_state_dict({key.removeprefix("adapter.pla."): source.get_tensor(key)
                                   for key in source.keys() if key.startswith("adapter.pla.")}, strict=True)
    with torch.inference_mode():
        projected = lookahead(F.embedding(tokens[:, :count].long(), table)).repeat_interleave(2, dim=1).transpose(1, 2)
        profile = {"prompt_mu.en": projected.contiguous(), "prompt_mel.en": mel[:, :2 * count].transpose(1, 2).contiguous(),
                   "spk.en": F.normalize(embedding, dim=-1)}
        temporary = output.with_suffix(".tmp")
        save_file(profile, temporary)
    temporary.chmod(0o600)
    VoicePrompt.from_baked_payload(temporary.read_bytes())
    temporary.replace(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("reference", "upstream", "model", "frontend", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    bake(args.reference, args.upstream, args.model, args.frontend, args.output)
