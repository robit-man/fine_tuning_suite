from itertools import groupby, product
from pathlib import Path
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from verify_opening_word_evidence import open_path_scores, summarize, window_ends


def test_open_competitor_marginalizes_blank_and_repeated_labels():
    # The greedy path for the first sample contains a repeated grapheme
    # separated by blank. The other sample's open reading is empty.
    logits = torch.tensor([[[.05, .9, .05], [.9, .05, .05]],
                           [[.85, .1, .05], [.8, .1, .1]],
                           [[.05, .8, .15], [.85, .1, .05]]], dtype=torch.float64).log()
    probabilities = open_path_scores(logits, 0, "cpu").exp()
    for index, transcript in enumerate(([1, 1], [])):
        mass = 0.
        for path in product(range(3), repeat=3):
            collapsed = [token for token, _ in groupby(path) if token]
            if collapsed == transcript:
                mass += logits[torch.arange(3), index, list(path)].sum().exp().item()
        assert probabilities[index].item() == pytest.approx(mass)


def test_rejected_rival_controls_still_contribute_to_false_acceptance_denominators():
    uncensored = {"after_true_word": {"expected": -.2}, "early": {"expected": -2}, "wrong_word": {"decoy": -.7}}
    selected = {"after_true_word": None, "early": None, "wrong_word": None}
    row = {"role": "human", "split": "dev", "expected": "YES", "views": {"None": uncensored, "0.0": selected}}
    counts = summarize([row], -1., 0.)["all"]
    assert counts["timed_word_eligible"] == counts["pre_word_eligible"] == counts["wrong_word_eligible"] == 1
    assert counts["timed_word_verified"] == counts["pre_word_false"] == counts["wrong_word_false"] == 0
    assert list(window_ends(319, 160)) == [160, 240]
