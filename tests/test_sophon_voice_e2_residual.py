from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/sophon-voice"))

from fit_e2_reference_residual import differentiate_chunk  # noqa: E402


def test_recomputed_native_steps_preserve_conditioning_gradients_with_left_context():
    prompt = torch.tensor([[[0.3, 0.6, 0.9]]])
    past = ([torch.tensor([[[0.8, 0.2]]]), torch.tensor([[[0.9, 0.5]]])], torch.tensor([[[0.8, 0.7]]]))
    stream = SimpleNamespace(P=3, ch=2, n=1, left=1, nt=2, noise=torch.arange(14).view(1, 1, -1) / 14,
                             chunks=[past], mur=prompt, mr=prompt / 2, pstates=[prompt / 4, prompt / 3],
                             ts=torch.tensor([0., .3, 1.]))

    def velocity(value, mu, cond, prompt_length, context, length):
        assert (prompt_length, context, length) == (3, 1, 2)
        # Time and conditioning both contribute so reversed recomputation order is observable.
        return (value.square() + mu * (stream._t + 1) + cond.mean(dim=-1, keepdim=True))[:, :, -length:]

    stream._vel = velocity
    seed = torch.tensor([[[.55, .64]]])
    eager_input = seed.clone().requires_grad_()
    recomputed_input = seed.clone().requires_grad_()
    eager = differentiate_chunk(stream, eager_input, recompute=False)
    recomputed = differentiate_chunk(stream, recomputed_input, recompute=True)
    torch.testing.assert_close(eager, recomputed)
    eager.sum().backward()
    recomputed.sum().backward()
    torch.testing.assert_close(eager_input.grad, recomputed_input.grad)
    assert (recomputed_input.grad.abs() > 0).all()
    assert stream.n == 1 and stream.chunks == [past]
