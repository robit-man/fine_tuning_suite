"""Verify a distilled whisper correction on actual prompted Talker packet boundaries."""

import argparse
import os
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, write_json
from fit_paired_whisper_mel import verified_file
from fit_whisper_native_state import DILATIONS, load_checkpoint
from fit_whisper_phone_aligned_mels import read_manifest


HISTORY = 4 * sum(DILATIONS)
NATIVE_WIDTH = 16


class CausalCorrection:
    """Keep only the stock left context required by the trained acoustic head."""

    def __init__(self, model):
        self.model = model
        self.mel_history = None
        self.condition_history = None

    @torch.inference_mode()
    def push(self, mel, conditioning, strength):
        if mel.shape != conditioning.shape or not mel.shape[-1]:
            raise ValueError("New mel and E2 conditioning packets must share the same nonempty frame clock")
        seen = 0 if self.mel_history is None else self.mel_history.shape[-1]
        stock = mel if not seen else torch.cat((self.mel_history, mel), dim=-1)
        native = conditioning if not seen else torch.cat((self.condition_history, conditioning), dim=-1)
        self.mel_history = stock[..., -HISTORY:].clone()
        self.condition_history = native[..., -HISTORY:].clone()
        if strength == 0.:
            return mel
        return self.model(stock, native, strength)[..., seen:]


def packets(total, batches):
    count = sum(batches)
    last = total - (count - 1) * NATIVE_WIDTH
    if count <= 0 or not 0 < last <= NATIVE_WIDTH:
        raise ValueError("Generated mel length disagrees with the recorded native decoder packet schedule")
    return (NATIVE_WIDTH,) * (count - 1) + (last,)


@torch.inference_mode()
def compare(model, mel, cond, widths, strength):
    expected = model(mel, cond, strength)
    stream = CausalCorrection(model)
    blocks = [stream.push(a, b, strength)
              for a, b in zip(mel.split(widths, dim=-1), cond.split(widths, dim=-1), strict=True)]
    actual = torch.cat(blocks, dim=-1)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)
    if strength == 0. and (not torch.equal(actual, mel) or not torch.equal(expected, mel)):
        raise ValueError("Zero strength must preserve the original native mel in every packet")
    return {"max_error": float((actual - expected).abs().max()), "equal": torch.equal(actual, expected)}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Packet arithmetic verification runs on CPU")
    torch.set_num_threads(2)
    fitting = read_manifest(args.fit / "fit/fit.json", args.fit / "fit-evidence.sha256")
    source = read_manifest(args.source / "native/summary.json", args.source / "capture-evidence.sha256")
    prompted = read_manifest(args.features / "mels.json", args.features / "mel-evidence.sha256")
    if prompted["generated_capture_sha256"] != digest(args.source / "native/summary.json"):
        raise ValueError("Prompted features require the exact original generation receipt")
    schedule = {row["id"]: row for row in source["rows"]}
    if len(fitting["folds"]) != 6 or len(schedule) != 22 or schedule.keys() != {row["id"] for row in prompted["rows"]}:
        raise ValueError("Use every fitted fold and all 22 locked fitting prompts")
    results = []
    for actor, entry in sorted(fitting["folds"].items()):
        pin = entry["checkpoint"]
        model = load_checkpoint(verified_file(args.fit / "fit", pin["file"], pin["sha256"]))
        for example in prompted["rows"]:
            key = example["id"]
            reference = schedule[key]
            if reference["waveform_sha256"] != example["waveform_sha256"]:
                raise ValueError(f"Prompted decoder features changed for {key}")
            data = load_file(verified_file(args.features, example["file"], example["sha256"]))
            mel, cond = (data[name][None] for name in ("mel", "e2_condition"))
            widths = packets(mel.shape[-1], reference["native_decoder_batches"])
            measures = {str(s): compare(model, mel, cond, widths, s) for s in (0., .5, 1.)}
            results.append({"fold": actor, "id": key, "frames": mel.shape[-1], "packets": len(widths),
                            "evaluations": measures})
        print(f"Prompted student packet folds {len(results) // 22}/6", flush=True)
    evaluations = [entry for row in results for entry in row["evaluations"].values()]
    write_json(args.out, {"scope": "Prompted native packet arithmetic on original generated fitting texts",
                          "prompt_count": len(schedule), "fold_count": len(fitting["folds"]),
                          "checks": len(evaluations), "max_mel_error": max(row["max_error"] for row in evaluations),
                          "bitwise_equal_checks": sum(row["equal"] for row in evaluations), "rows": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "source", "features", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
