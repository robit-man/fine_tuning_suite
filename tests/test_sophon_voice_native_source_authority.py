from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "sophon-voice"))
from native_source_authority import ConditionalFeatureResidual, NativeSourceAuthority


def test_source_authority_zero_and_causal_frame_geometry():
    torch.manual_seed(7)
    residual = ConditionalFeatureResidual(8, 4)
    with torch.no_grad():
        residual.up.weight.normal_()
    source = torch.randn(2, 8, 23)
    control = torch.tensor([[0., 2., 4., 0.], [0., -2., 0., -4.]])
    full = NativeSourceAuthority.frame_command(control, 23, 6, True)
    prefix = NativeSourceAuthority.frame_command(control[:, :3], 17, 6, True)
    assert torch.equal(full[..., :17], prefix)
    output = residual(source, full)
    assert torch.equal(output[full.expand_as(source) == 0], source[full.expand_as(source) == 0])
    assert torch.equal(residual(source, torch.zeros_like(full)), source)
    output.square().mean().backward()
    assert residual.up.weight.grad is not None
    assert torch.isfinite(residual.up.weight.grad).all()
