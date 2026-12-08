from types import SimpleNamespace

import pytest

from training_suite.training.acoustic_projection import AcousticEntityFocus
from training_suite.training.qwen4_acoustic_entity_loss import entity_weighted_loss, focused_token_offsets


def test_locates_value_in_the_authored_argument_with_native_byte_boundaries():
    pieces = [b"Lyon elsewhere", b"\n<parameter=city>\nL", b"yon", b"\n</parameter>", b" tail"]
    assert focused_token_offsets(pieces, AcousticEntityFocus("Lyon", "city")) == [1, 2]
    assert focused_token_offsets([b"Visiting ", b"M\xc3", b"\xa9xico", b"."], AcousticEntityFocus("México")) == [1, 2]
    with pytest.raises(ValueError, match="one native assistant label span"):
        focused_token_offsets(pieces, AcousticEntityFocus("Lyon"))


def test_weighted_loss_keeps_the_shifted_native_predictions_and_gradient():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    labels = torch.tensor([[-100, -100, 0, 1, 2, -100]])
    logits = torch.tensor([[[0., 0., 0.], [3., 1., 0.], [1., 2., 0.], [2., 0., 1.], [0., 0., 0.], [0., 0., 0.]]],
                          requires_grad=True)
    ids = torch.tensor([[3, 3, 0, 1, 2, 3]])

    def model(*, inputs_embeds, ple_input_ids, logits_to_keep, use_cache, output_router_logits):
        assert ple_input_ids is ids and use_cache is False and output_router_logits is False
        assert logits_to_keep.tolist() == [1, 2, 3]
        return SimpleNamespace(logits=inputs_embeds.index_select(1, logits_to_keep))

    token_bytes = [b"Read ", b"Lyon", b"."]
    backplane = SimpleNamespace(tokenizer=SimpleNamespace(model=SimpleNamespace(decode_single_token_bytes=token_bytes.__getitem__)),
                                model=model)
    packed = SimpleNamespace(labels=labels, input_ids=ids, inputs_embeds=logits)
    loss = entity_weighted_loss(backplane, packed, AcousticEntityFocus("Lyon"), 4.)
    reference = F.cross_entropy(logits[0, 1:4], labels[0, 2:5], reduction="none")
    assert loss.item() == pytest.approx(torch.dot(reference, torch.tensor([1., 4., 1.])).item() / 6)
    loss.backward()
    assert logits.grad[0, 2].abs().sum() > 0
    assert logits.grad[0, 0].count_nonzero() == 0
