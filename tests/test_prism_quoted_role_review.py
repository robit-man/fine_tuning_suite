from pathlib import Path

import pytest


def test_quoted_role_review_checks_completeness_and_recomputes_words_and_cues(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from review_prism_quoted_role import verify_acoustic

    registration = [{"id": "panel-perform", "style": "neutral", "level": 0, "task": "fixed_reading",
                     "role_contrast": "panel", "verbatim": "Close the door.", "expected": "Close the door."}]
    row = {"id": "panel-perform", "style": "neutral", "level": 0, "task": "fixed_reading", "role": "perform",
           "role_contrast": "panel", "expected": "Close the door.", "answer": "Close the door.", "valid_cues": True,
           "error": None, "wer": 0., "unrequested_tools": [], "exact_words_and_cue_positions": True}
    summary = {"cases": 1, "rows": [row], "exact_words_and_cue_positions": 1,
               "role_contrast": {"perform_cases": 1, "verbatim_performances": 1, "review_cases": 0,
                                 "speakable_replies_to_review_requests": 0}}

    assert verify_acoustic(registration, summary, [row])["verbatim_performances"] == 1
    with pytest.raises(ValueError, match="every registered case"):
        verify_acoustic(registration, summary, [])

    row["answer"] = "Close the window."
    with pytest.raises(ValueError, match="Saved word score"):
        verify_acoustic(registration, summary, [row])

    row["answer"] = "Close the door."
    row["exact_words_and_cue_positions"] = False
    with pytest.raises(ValueError, match="Saved cue placement"):
        verify_acoustic(registration, summary, [row])


def test_quotation_input_control_pairs_the_same_role_and_strength(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from review_prism_quoted_role import paired_input_stats

    audio = {"id": "panel-perform", "level": 2, "role": "perform", "style": "neutral", "task": "conversational_reply",
             "expected": "Close the door.", "answer": "Close the window.", "valid_cues": True,
             "wer": 1 / 3, "error": None, "unrequested_tools": []}
    text = {**audio, "answer": audio["expected"], "wer": 0.}
    report = paired_input_stats([audio], [text])
    assert report["exact_by_lane"] == {"both": 0, "audio_only": 0, "transcript_only": 1, "neither": 0}
    with pytest.raises(ValueError, match="same role and strength"):
        paired_input_stats([audio], [{**text, "level": 4}])
