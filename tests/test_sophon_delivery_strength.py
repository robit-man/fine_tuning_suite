from pathlib import Path


def test_calibration_measures_a_fitting_fold_schedule_on_unseen_scripts(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from calibrate_native_delivery_strength import calibrate

    fractions = {"stock": 0, "0": 0, "25": .2, "50": .8, "75": .4, "100": .7, "125": .95, "150": 1}
    rows = []
    for fold in range(4):
        for case in range(6):
            arms = {arm: {"target_fraction": fraction, "word_edits": int(fold == 0 and arm == "50"),
                          "first_word": True, "baked_voice_cosine": .6} for arm, fraction in fractions.items()}
            rows.append({"fold": fold, "script": f"{fold}/{case}", "words": 10,
                         "zero_pcm_matches": True, "arms": arms})

    result = calibrate(rows, list(fractions), ("0", "50", "100", "150"))

    assert result["baseline"]["ordered_steps"] == 48
    assert result["out_of_fold"]["registered_steps"] == 72
    assert result["folds"][0]["schedule"] == ("0", "25", "50", "150")
    assert all(fold["schedule"] == ("0", "25", "75", "150") for fold in result["folds"][1:])
    assert result["out_of_fold"]["ordered_steps"] == 72
    assert result["out_of_fold"]["middle_strength_word_delta"] == 6
    assert result["proposal_for_independent_test"] is None
