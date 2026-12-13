"""Differentiable phonetic supervision on the original native emission clock."""

from dataclasses import dataclass
from pathlib import Path

import torch
from audit_opening_breath import digest, read_pinned
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

PHONE_LOSS_WEIGHT = .1


@dataclass(frozen=True)
class PhoneTargets:
    positions: Tensor
    probabilities: Tensor
    weights: Tensor
    code_count: int
    opposite_probabilities: Tensor | None = None
    contrast_weights: Tensor | None = None


def emission_slots(frame_count, code_count, device):
    slots = torch.arange(4 * frame_count, device=device)
    slots = slots[slots % 26 != 25][:code_count]
    if len(slots) != code_count:
        raise ValueError("Phone supervision exceeds the native speech-code clock")
    return slots


def read_phone_targets(values, code_count):
    positions, probabilities, weights = (values[key] for key in ("positions", "probabilities", "weights"))
    if (positions.dtype != torch.long or positions.ndim != 1 or not 0 < len(positions) < code_count
            or positions[0] < 0 or positions[-1] >= code_count or not torch.all(positions.diff() > 0)
            or weights.shape != positions.shape or not weights.isfinite().all() or (weights <= 0).any() or (weights > 1).any()
            or probabilities.ndim != 2 or probabilities.shape[0] != len(positions) or not probabilities.isfinite().all()
            or (probabilities < 0).any() or not torch.allclose(probabilities.sum(dim=1), torch.ones_like(weights), atol=1e-4)):
        raise ValueError("Invalid phonetic distributions or protected native-code geometry")
    opposite = values.get("opposite_probabilities")
    contrast_weights = values.get("contrast_weights")
    if (opposite is None) != (contrast_weights is None):
        raise ValueError("Phonetic contrasts require both opposite targets and measured support weights")
    if opposite is not None and (
            opposite.shape != probabilities.shape or not opposite.isfinite().all() or (opposite < 0).any()
            or not torch.allclose(opposite.sum(dim=1), torch.ones_like(weights), atol=1e-4)
            or contrast_weights.shape != weights.shape or not contrast_weights.isfinite().all()
            or (contrast_weights < 0).any() or (contrast_weights > weights).any()):
        raise ValueError("Invalid opposite pronunciation distributions or support weights")
    return PhoneTargets(positions, probabilities.float(), weights.float(), code_count,
                        opposite.float() if opposite is not None else None,
                        contrast_weights.float() if contrast_weights is not None else None)


def phonetic_loss(log_probs, target):
    human = (target.probabilities * log_probs).sum(dim=1)
    loss = -(human * target.weights).sum()
    if target.opposite_probabilities is not None:
        opposite = (target.opposite_probabilities * log_probs).sum(dim=1)
        loss += (F.softplus(opposite - human) * target.contrast_weights).sum()
    return loss / target.weights.sum()


class PhoneReadout(nn.Module):
    def __init__(self, tensors):
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name, value)

    def forward(self, frames, target, slots):
        indices = slots[target.positions]
        normalized = F.normalize(frames[indices // 4].float(), dim=1, eps=1e-7)
        features = torch.cat((normalized, F.one_hot(indices % 4, num_classes=4).float()), dim=1)
        reduced = (features - self.pca_mean) @ self.pca_axes.T
        standardized = (reduced - self.feature_center) / self.feature_scale
        log_probs = F.log_softmax(F.linear(standardized, self.weight, self.bias) / self.temperature, dim=-1)
        return phonetic_loss(log_probs, target)


def load_phone_readout(spec, channels, device):
    receipt = spec["readout"]
    summary = read_pinned(Path(receipt["path"]), receipt["sha256"])
    checkpoint = summary["conditional_checkpoint"]
    weights = Path(spec["weights"]["path"])
    if (not checkpoint or summary["conditional_loss"] != "calibrated-squared-error"
            or checkpoint["sha256"] != spec["weights"]["sha256"] or digest(weights) != checkpoint["sha256"]):
        raise ValueError("The phonetic training loss must use the sealed qualified readout")
    with safe_open(weights, framework="pt", device="cpu") as archive:
        metadata = archive.metadata()
    fields = load_file(weights, device=str(device))
    dimensions = {"pca_mean": (channels + 4,), "pca_axes": (64, channels + 4), "feature_center": (64,),
                  "feature_scale": (64,), "weight": (len(checkpoint["teacher_vocabulary"]) - 1, 64),
                  "bias": (len(checkpoint["teacher_vocabulary"]) - 1,), "temperature": (1,)}
    if (fields.keys() != dimensions.keys() or metadata["teacher_sha256"] != summary["teacher_sha256"]
            or int(metadata["blank_id"]) != checkpoint["blank_id"] or metadata["conditional_loss"] != summary["conditional_loss"]
            or any(value.shape != dimensions[name] or value.dtype != torch.float32 or not value.isfinite().all()
                   for name, value in fields.items()) or (fields["feature_scale"] <= 0).any() or fields["temperature"][0] <= 0):
        raise ValueError("The calibrated phone tensors do not match the original latent geometry")
    return PhoneReadout(fields)
