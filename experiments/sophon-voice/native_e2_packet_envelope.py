"""Signed targets for the low-band envelope component tied to the E2 packet grid."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_opening_breath import read_pinned
from e2_projection import PACKET_FRAMES
from fit_paired_whisper_mel import verified_file
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, cue_bounds


def low_envelope(mel):
    return torch.logsumexp(2 * mel[:4], dim=0) * (10 / torch.log(mel.new_tensor(10.)))


@dataclass(frozen=True)
class PacketEnvelopeTarget:
    frames: torch.Tensor
    projection: torch.Tensor
    correction: torch.Tensor


def signed_target(origin, shifted, interval, min_pulse):
    if origin.shape != shifted.shape or origin.ndim != 2 or origin.shape[0] < 4:
        raise ValueError("The shifted targets must share the original mel frame clock")
    if interval is None:
        return None
    start, end = interval
    times = (torch.arange(origin.shape[-1], device=origin.device, dtype=torch.float64) + .5) * HOP / SAMPLE_RATE
    frames = torch.where((times >= start) & (times < end))[0]
    if len(frames) < 2 * PACKET_FRAMES:
        return None
    phase = times[frames] * (2 * torch.pi * SAMPLE_RATE / (PACKET_FRAMES * HOP))
    design = torch.stack((torch.ones_like(phase), torch.linspace(-1., 1., len(phase), device=origin.device),
                          phase.cos(), phase.sin()), dim=-1)
    projection = torch.linalg.pinv(design)[-2:].to(origin.dtype)
    first, second = [projection @ low_envelope(mel[:, frames]) for mel in (origin, shifted)]
    if min(float(first.norm()), float(second.norm())) * 2 < min_pulse or float(first @ second) >= 0.:
        return None
    correction = (second - first) / 2.
    if float((first + correction).norm()) >= float(first.norm()):
        return None
    return PacketEnvelopeTarget(frames, projection, correction)


def signed_envelope_cost(candidate, original, target):
    if candidate.shape != original.shape:
        raise ValueError("The decoder correction must preserve the original mel clock")
    movement = target.projection @ (low_envelope(candidate[:, target.frames]) - low_envelope(original[:, target.frames]))
    return torch.nn.functional.smooth_l1_loss(movement / 10., target.correction / 10., beta=.10)


def origin_tables(path, checksum, training_sources):
    plan = read_pinned(path, checksum)
    tables = {}
    for entry in plan["cohorts"]:
        source = Path(entry["archive"]).resolve()
        if source not in training_sources:
            continue
        origin = Path(entry["origin"]).resolve()
        observed = read_pinned(origin / "context/summary.json", entry["origin_sha256"])
        if (source in tables or observed["origins"] != [0, 8]
                or observed["target_sha256"] != entry["target_sha256"]
                or entry["target_sha256"] != training_sources[source]):
            raise ValueError("Signed training requires one matching origin-0/8 trace per training archive")
        rows = {row["id"]: row for row in observed["rows"]}
        if len(rows) != len(observed["rows"]):
            raise ValueError("Duplicate observations in a shifted origin trace")
        tables[source] = origin, rows
    if tables.keys() != training_sources.keys():
        raise ValueError("Verify all active fitting archives before constructing signed targets")
    return tables


def target_for_take(table, row, item, anchors, device, min_pulse):
    origin, rows = table
    trace = rows[row["id"]]
    if trace["waveform_sha256"] != row["waveform_sha256"] or trace["frames"] != row["frames"]:
        raise ValueError("Shifted origins must use the same original waveform and frame clock")
    bounds = cue_bounds(item, anchors, trace["frames"] * HOP / SAMPLE_RATE)
    if bounds is None:
        return None
    paired = load_file(verified_file(origin / "context", trace["file"], trace["sha256"]), device=device)
    return signed_target(paired["mel_0"], paired["mel_8"], bounds, min_pulse)
