"""Weight reviewed spoken names in the native assistant targets during training."""

from __future__ import annotations

from itertools import accumulate

from training_suite.training.acoustic_projection import AcousticEntityFocus


def focused_token_offsets(pieces: list[bytes], focus: AcousticEntityFocus) -> list[int]:
    """Locate argument or transcript bytes after native tokenization, preserving BPE boundaries."""
    value = focus.value.encode()
    if not value:
        raise ValueError("an acoustic focus requires a nonempty authored entity")
    before = f"<parameter={focus.argument}>\n".encode() if focus.argument else b""
    after = b"\n</parameter>" if focus.argument else b""
    anchor = before + value + after
    body = b"".join(pieces)
    block = body.find(anchor)
    if block < 0 or body.find(anchor, block + 1) != -1:
        raise ValueError("the authored entity does not have one native assistant label span")
    start = block + len(before)
    stop = start + len(value)
    offsets = list(accumulate(map(len, pieces), initial=0))
    return [index for index, (left, right) in enumerate(zip(offsets, offsets[1:])) if left < stop and right > start]


def entity_weighted_loss(backplane, packed, focus: AcousticEntityFocus, weight: float):
    import torch
    from torch.nn import functional as F

    if packed.inputs_embeds is None or packed.labels is None or packed.labels.shape[0] != 1:
        raise ValueError("entity loss requires one native supervised acoustic span")
    labels = packed.labels[0]
    positions = labels.ne(-100).nonzero().flatten()
    if positions.numel() == 0 or int(positions[0]) <= 0:
        raise ValueError("entity loss needs causal assistant labels following a prefix")
    targets = labels.index_select(0, positions)
    token_bytes = backplane.tokenizer.model.decode_single_token_bytes
    highlighted = focused_token_offsets([token_bytes(token) for token in targets.tolist()], focus)
    outputs = backplane.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                              logits_to_keep=positions - 1, use_cache=False, output_router_logits=False)
    losses = F.cross_entropy(outputs.logits[0].float(), targets, reduction="none")
    weights = torch.ones_like(losses)
    weights[highlighted] = weight
    return (losses * weights).sum() / weights.sum()
