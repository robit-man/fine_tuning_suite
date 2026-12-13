"""Train phrase controls against fixed original Talker mels and paired human delivery."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned
from fit_e2_reference_residual import differentiate_chunk
from probe_phrase_delivery_gradient import PhraseDeliveryReadout, load_mel


AXES = ("voiced_fraction", "relative_rms_db_spread")
ERROR_FIELDS = ("phrase_voiced_error", "phrase_energy_error_db")
AXIS_LOSSES = ("phrase_voiced_loss", "phrase_energy_loss")
LOSS_WEIGHT = .25


@dataclass
class PhraseInputs:
    readout: PhraseDeliveryReadout
    targets: dict
    anchors: dict
    center: Path
    scales: torch.Tensor


@dataclass
class AcousticAnchor:
    frames: torch.Tensor
    reference: torch.Tensor
    take: dict
    streams: list
    eager_chunks: list
    gradient_chunks: list
    gradient_mel: torch.Tensor
    original_mel: torch.Tensor
    reference_response: torch.Tensor


def read_phrase_inputs(args, rows, links, groups, styles, core):
    binding = read_pinned(args.phrase_fit, args.phrase_fit_sha256)
    registration_pin = binding["registration"]
    registration = read_pinned(Path(registration_pin["path"]), registration_pin["sha256"])
    source = registration["inputs"]
    expected = {"optimizer_pairs": args.registration_sha256, "target_frames": args.targets_sha256,
                "native_lexical_replay": args.lexical_replay_sha256, "warm_start_summary": args.initial_fit_sha256}
    if (any(source[name]["sha256"] != sha for name, sha in expected.items()) or registration["groups"] != groups
            or registration["native_audit"]["sha256"] != args.audit_sha256):
        raise ValueError("Phrase supervision requires the registered split, lexical replay and warm start")
    base = read_pinned(args.initial_fit, args.initial_fit_sha256)
    pitch = source.get("word_pitch_targets", {"sha256": base["pitch_targets_sha256"]})
    if pitch["sha256"] != args.pitch_targets_sha256:
        raise ValueError("Phrase supervision preserves the warm-start pitch objective")
    gradient_pin = binding["teacher_forced_gradient"]
    gradient = read_pinned(Path(gradient_pin["path"]), gradient_pin["sha256"])
    if (gradient["audit_sha256"] != args.audit_sha256 or gradient["proof_sha256"] != source["acoustic_gradient"]["sha256"]
            or {entry["style"] for entry in gradient["rows"]} != set(styles)
            or any(min(entry["condition_gradients"]) <= 0 for entry in gradient["rows"])):
        raise ValueError("Phrase supervision requires verified original Talker gradients on all six styles")
    mel_pin = binding["original_neutral_mels"]
    mel_summary = Path(mel_pin["path"])
    receipts = read_pinned(mel_summary, mel_pin["sha256"])
    anchor_pin = binding.get("original_anchor_registration", registration_pin)
    if anchor_pin != registration_pin:
        anchor_registration = read_pinned(Path(anchor_pin["path"]), anchor_pin["sha256"])
        if (anchor_registration["groups"] != groups or anchor_registration["native_audit"] != registration["native_audit"]
                or anchor_registration["inputs"]["target_frames"]["sha256"] != args.targets_sha256):
            raise ValueError("The earlier neutral anchor registration differs from this optimizer cohort")
    if receipts["registration_sha256"] != anchor_pin["sha256"] or receipts["audit_sha256"] != args.audit_sha256:
        raise ValueError("The optimizer neutral mels differ from the registered Talker or split")
    stock, = {Path(row["pair"]["native_latent_file"]).parent for row in rows.values()}
    stock_captures = read_pinned(stock / "summary.json", receipts["stock_summary_sha256"])
    takes = {take["id"]: take for take in stock_captures["rows"]}
    anchors, seen = {}, set()
    for entry in receipts["rows"]:
        take = takes[entry["id"]]
        if take["latent_sha256"] != entry["latent_sha256"] or take["waveform_sha256"] != entry["waveform_sha256"]:
            raise ValueError("Original neutral anchor hashes differ from the registered speech")
        if entry["id"] in anchors or seen.intersection(entry["paired_targets"]):
            raise ValueError("Original neutral anchor coverage overlaps")
        for key in entry["paired_targets"]:
            pair = rows[key]["pair"]
            if (Path(pair["native_latent_file"]).stem != entry["id"]
                    or pair["native_latent_sha256"] != entry["latent_sha256"]):
                raise ValueError(f"Original neutral anchor differs for {key}")
        anchors[entry["id"]] = (take, entry)
        seen.update(entry["paired_targets"])
    if seen != rows.keys() or len(anchors) != receipts["anchors"]:
        raise ValueError("Exact native neutral mels must cover the entire optimizer split")
    assets = [source[name] for name in ("voicing_weights", "relative_energy_weights")]
    parameters = []
    for asset in assets:
        path = Path(asset["path"])
        if digest(path) != asset["sha256"]:
            raise ValueError(f"Frozen phrase weights changed for {path}")
        with np.load(path, allow_pickle=False) as values:
            parameters.append(dict(values))
    voicing, energy = parameters
    if energy["styles"].tolist() != styles:
        raise ValueError("Frozen energy parameters have a different style order")
    readout = PhraseDeliveryReadout(core.hift.f0_predictor, voicing, energy["coefficients"][-60:]).to("cuda")
    targets = {key: tuple(link["acoustic_target"][registration["axis_index"][axis]] for axis in AXES)
               for key, link in links.items()}
    scales = torch.tensor([registration["training_absolute_delta_75th_percentile"][axis] for axis in AXES], device="cuda")
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Both phrase target scales must be finite and positive")
    return PhraseInputs(readout, targets, anchors, mel_summary.parent, scales)


def adapter_chunks(engine, core, frames, take):
    render = engine.Render(core, take["language"])
    for plan in take["native_adapter_plans"]:
        start, stop, _, _ = plan
        project = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
        render.ad_apply(project, plan)
    count = sum(take["native_decoder_batches"])
    chunks = [render.take(True, len(frames)) for _ in range(count)]
    if any(chunk is None for chunk in chunks) or render.take(True, len(frames)) is not None:
        raise ValueError("The registered native adapter schedule changed")
    return [chunk[0] for chunk in chunks]


def prepare_anchor(engine, core, inputs, reference_id, frames, reference):
    take, entry = inputs.anchors[reference_id]
    original = load_mel((inputs.center / entry["mel"], entry))
    with torch.no_grad():
        eager_chunks = adapter_chunks(engine, core, frames, take)
        original_mel = torch.as_tensor(original, device=frames.device)
        response = inputs.readout(original_mel)
        stream = engine.Render(core, take["language"]).v2
        stream.use_graph = False
    streams, gradient_mels = [], []
    with torch.enable_grad():
        neutral = frames.detach().float().requires_grad_()
        gradient_chunks = [chunk.detach() for chunk in adapter_chunks(engine, core, neutral, take)]
        for chunk in eager_chunks:
            before = copy(stream)
            before.chunks = list(stream.chunks)
            streams.append(before)
            value = differentiate_chunk(before, chunk.detach().requires_grad_(), recompute=True).detach()
            gradient_mels.append(value)
            with torch.no_grad():
                native = stream.gen(chunk)
                torch.testing.assert_close(native, value, rtol=1e-5, atol=2e-6)
    gradient_mel = torch.cat(gradient_mels, dim=-1)[0]
    if gradient_mel.shape != original_mel.shape:
        raise ValueError("Phrase eager reference and original production mel clocks disagree")
    return AcousticAnchor(frames, reference, take, streams, eager_chunks, gradient_chunks, gradient_mel, original_mel, response)


def anchored_mel(engine, core, anchor, predicted, *, training):
    recovered = anchor.frames.float() + (predicted - anchor.reference)
    conditioning = adapter_chunks(engine, core, recovered, anchor.take)
    if not training:
        conditioning = [chunk.detach() for chunk in conditioning]
    proposed = []
    for before, native, current, reference in zip(anchor.streams, anchor.eager_chunks, conditioning,
                                                   anchor.gradient_chunks, strict=True):
        changed = native + (current - reference)
        if not training:
            # Use the same kernel selection without retaining previous chunks' gradient graphs.
            changed.requires_grad_()
        value = differentiate_chunk(before, changed, recompute=True)
        proposed.append(value if training else value.detach())
        del value
    delta_mel = torch.cat(proposed, dim=-1)[0] - anchor.gradient_mel
    return anchor.original_mel + delta_mel


def phrase_loss(inputs, key, anchor, mel, *, training, absolute_error=False):
    with torch.set_grad_enabled(training):
        response = inputs.readout(mel) - anchor.reference_response
        target = response.new_tensor(inputs.targets[key])
        if training and absolute_error:
            per_axis = (response - target).abs() / inputs.scales
        else:
            per_axis = F.smooth_l1_loss(response / inputs.scales, target / inputs.scales, reduction="none")
        loss = per_axis.mean()
    error = (response - target).abs().detach()
    return LOSS_WEIGHT * loss, {"phrase_loss": loss, **dict(zip(ERROR_FIELDS, error, strict=True)),
                               **dict(zip(AXIS_LOSSES, per_axis, strict=True))}


def gradient_relationships(terms, condition):
    required = (*AXIS_LOSSES, "replay_code_loss")
    losses = (*required, "pitch_loss") if "pitch_loss" in terms else required
    gradients = []
    for index, field in enumerate(losses):
        vector, = torch.autograd.grad(terms[field], condition, retain_graph=index + 1 < len(losses))
        if not torch.isfinite(vector).all():
            raise ValueError(f"Nonfinite native conditioning gradient for {field}")
        gradients.append(vector)
    norms = [float(vector.norm()) for vector in gradients]
    cosines = {}
    for left, first in enumerate(losses):
        for right in range(left + 1, len(losses)):
            denominator = norms[left] * norms[right]
            value = float(torch.dot(gradients[left], gradients[right])) / denominator if denominator else None
            cosines[f"{first}/{losses[right]}"] = value
    return {"losses": {field: float(terms[field].detach()) for field in losses},
            "word_pitch_observed": "pitch_loss" in terms,
            "gradient_norms": dict(zip(losses, norms, strict=True)), "cosines": cosines}
