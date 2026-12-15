import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from fit_graded_lexical_rehearsal import contributing_code_mask
from classify_grade_training_replay import CLOCK_FIELDS, choose_donor
from fit_graded_order import human_endpoint_groups, strength_objective
from fit_grade_trajectory_replay import overstay_alignment
from score_native_grade_response import compare
from training_suite.training.sophon_voice.data import transcript_digest


POLICY = {
    "axis_scales": [3., 6., 80., 80.],
    "huber_delta": 1.,
    "ordinal_gate": .75,
    "min_common_word_fraction": .65,
}


def recording(pitch, *, harmonicity=0., ctc=0):
    return {"word_axes": {"0": [pitch, harmonicity, 0., 0.]}, "word_edits": [ctc, 0]}


def case(medium, *, added_edits=0):
    return {
        "id": "reading",
        "style": "fear",
        "targets": {"0": [[1., 2.], [0., 0.], [0., 0.], [0., 0.]]},
        "arms": {
            "stock": recording(0.),
            "previous-light": recording(.1),
            "previous-strong": recording(.2),
            "low": recording(1.),
            "medium": recording(medium),
            "high": recording(2., ctc=added_edits),
            "other-direction": recording(0., harmonicity=None),
        },
    }


def evaluate(row):
    return compare([row], POLICY, "low", "medium", "high", ("previous-light", "previous-strong"))


def test_grade_curves_use_the_mask_common_to_every_arm():
    scored = evaluate(case(1.5))
    assert (scored["scored_cells"], scored["registered_cells"]) == (3, 4)
    assert scored["candidate_endpoint_loss"] == [0., 0.]
    assert (scored["ordered_steps"], scored["registered_steps"]) == (3, 3)
    assert scored["eligible"]


def test_endpoint_matches_cannot_hide_word_errors_or_a_reversed_step():
    scored = evaluate(case(2.5, added_edits=1))
    assert scored["target_agreement_pass"]
    assert scored["ordered_steps"] == 2
    assert scored["additional_word_checks"] == 1
    assert not scored["eligible"]


def test_lexical_code_targets_include_projection_context_and_dropped_tokens():
    def keep65(start, size):
        return (torch.arange(start, start + size) % 26 != 25).repeat_interleave(2)

    engine = SimpleNamespace(keep65=keep65)
    projection = SimpleNamespace(conv2=SimpleNamespace(kernel_size=(3,)), pre_lookahead_len=3)
    mask = contributing_code_mask(engine, projection, (0, 10, 6, 7), "cpu")
    # The emitted positions are 24, 26 and 27. Position 25 still conditions neighbors.
    assert mask.nonzero().flatten().tolist() == list(range(22, 31))


def test_order_loss_requires_reference_magnitude_and_adjacent_progression():
    endpoints = torch.tensor([[[1.5, 0., 0.], [3., 0., 0.]]])
    steps = torch.tensor([.5, .25, .25])
    ordered = torch.tensor([[[1.5, 0., 0.]], [[2.25, 0., 0.]], [[3., 0., 0.]]])
    exact, measured = strength_objective(ordered, endpoints, steps)
    weak, _ = strength_objective(ordered * .1, endpoints, steps)
    reversed_order, _ = strength_objective(ordered.flip(0), endpoints, steps)
    torch.testing.assert_close(measured, steps)
    assert exact == 0
    assert weak > exact
    assert reversed_order > weak


def test_human_target_admits_only_one_strong_grade_on_a_verified_native_span():
    text = "You can stay here."
    pin = transcript_digest(text)
    anchor = {"id": "reading", "latent_sha256": "latent", "waveform_sha256": "wave", "window_s": [.3, .6]}
    take = dict(anchor, tagged_text=text, audio_seconds=1., native_replay_exact=True)
    label = {
        "text": text, "text_sha256": pin, "index": 2, "word": "stay", "neighborhood": ["can", "stay", "here"],
        "native": anchor, "direction": "happiness", "neutral": {"window_s": [.2, .6]},
        "endpoint": {"pitch_st": 4.5, "periodicity_db": -1.5, "duration_change_in_agreed_word_span_ms": 100.},
    }
    target, = human_endpoint_groups([label], {"reading": take}, set())["reading", "happiness"]
    assert target["native"] == {"start_s": .3, "end_s": .6}
    assert target["targets"] == pytest.approx([4.5, -1.5, -.22314355])
    with pytest.raises(ValueError, match="protected-split"):
        human_endpoint_groups([label], {"reading": take}, {pin})
    with pytest.raises(ValueError, match="protected-split"):
        human_endpoint_groups([label], {"reading": dict(take, waveform_sha256="changed")}, set())


def test_generated_overstay_keeps_the_clean_token_boundary_without_relabeling_other_tokens():
    failed = [0, 1, 1, 1, 1, 1, 2, 3, 3, 4]
    clean = [0, 1, 1, 2, 4]
    assert overstay_alignment(failed, clean) == ([2, 3, 4, 5], [2, 2, 2, 2])
    assert overstay_alignment(clean, clean) == ([], [])


def test_generated_code_donor_prefers_an_exact_clean_timeline_to_a_same_grade_mismatch():
    take = dict.fromkeys(CLOCK_FIELDS, 1)
    controls = {"stock": take, "reference-medium": dict(take, replay_samples=2), "reference-low": take}
    edits = {"stock": [0, 0], "reference-medium": [0, 0], "reference-low": [1, 0]}
    assert choose_donor(take, controls, edits, "medium") == ("stock", True)
    edits["stock"] = [0, 1]
    assert choose_donor(take, controls, edits, "medium") == ("reference-medium", False)
