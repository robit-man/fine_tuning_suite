from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/phosphor-prism"), str(ROOT / "experiments/sophon-omni-native")]

from probe_prism_acoustic_subspace import principal_speech_directions, preserve_subspace  # noqa: E402


def test_speech_subspace_preserves_the_parent_affine_response_and_keeps_orthogonal_changes():
    parent = np.array([[1., 2., 3.], [2., 3., 4.]], dtype=np.float32)
    bias = np.array([0.5, 1.0], dtype=np.float32)
    continuation = parent + np.array([[2., 3., 4.], [3., 2., 1.]], dtype=np.float32)
    center, basis = np.array([1., 2., 3.]), np.eye(3)[:, :2]
    weight, offset = preserve_subspace(parent, bias, continuation, center, basis)
    for point in (center, center + np.array([12., -14., 0.])):
        np.testing.assert_allclose(weight @ point + offset, parent @ point + bias)
    np.testing.assert_allclose(weight[:, -1], continuation[:, -1])


def test_speech_anchors_deduplicate_feature_rows_and_weight_recordings_equally():
    longer = np.array([[0., 1.], [0., 1.], [0., 1.], [0., 1.]])
    shorter = np.array([[0., 3.]])
    mean, basis, explained, identities, frames = principal_speech_directions([longer, shorter, longer])
    np.testing.assert_allclose(mean, [0., 2.])
    np.testing.assert_allclose(np.abs(basis[:, 0]), [0., 1.])
    np.testing.assert_allclose(explained, [1., 1.])
    assert len(identities) == 2 and frames == 5
