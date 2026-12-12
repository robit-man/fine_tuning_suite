from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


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


def test_confirmation_locks_a_passing_schedule_and_checks_script_overlap(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from confirm_native_delivery_strength import lock

    def put(name, payload):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        return path, sha256(path.read_bytes()).hexdigest()

    training, training_pin = put("training", {
        "sources": {}, "seed": 9, "arms": ["stock", "0", "25", "50", "100", "150"],
        "panels": {"sad": {"cases": {"train": {"text_sha256": "training-script"}}}},
    })
    prompt, prompt_pin = put("inputs", [["sample", "en", "Read the remaining cards."]])
    pair = {"id": "sample", "style": "sad", "script_sha256": "independent-script",
            "neutral": {"take": "plain"}, "directed": {"take": "marked"}}
    manifest = {"scope": "Fixture", "calibration_registration_sha256": training_pin,
                "pairs": [pair], "panels": {"sad": {"path": str(prompt), "sha256": prompt_pin, "pairs": 1}},
                "registered_previous_schedule_percent": [0, 50, 100, 150], "gates": {}}
    panel, panel_pin = put("panel", manifest)
    features, features_pin = put("features", {"registration_sha256": panel_pin, "cases": {"sample": {}}})
    result = {"registration_sha256": training_pin, "training_gate_passed": True,
              "proposal_for_independent_test": ["0", "25", "50", "150"], "training_feature_scale": [1, 0]}
    selection, selection_pin = put("selection", result)
    args = SimpleNamespace(panel=panel, panel_sha256=panel_pin, training_registration=training,
                           training_registration_sha256=training_pin, selection=selection, selection_sha256=selection_pin,
                           reference_features=features, reference_features_sha256=features_pin)

    registered = lock(args)
    assert registered["candidate_schedule"] == ["0", "25", "50", "150"]
    assert registered["arms"] == ["stock", "0", "25", "50", "100", "150"]

    pair["script_sha256"] = "training-script"
    args.panel, args.panel_sha256 = put("panel", manifest)
    args.reference_features, args.reference_features_sha256 = put("features", {
        "registration_sha256": args.panel_sha256, "cases": {"sample": {}},
    })
    with pytest.raises(ValueError, match="independent scripts"):
        lock(args)

    result["training_gate_passed"] = False
    args.selection, args.selection_sha256 = put("selection", result)
    with pytest.raises(ValueError, match="passing selection"):
        lock(args)


def test_matching_condition_magnitudes_preserves_each_source_direction(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from prepare_native_strength_directions import match_norm

    source = np.array([[3., 4.], [-6., 8.]])
    anchor = np.array([[0., 2.], [1., 0.]])
    matched, original_norm, target_norm, actual_norm = match_norm(source, anchor)

    assert matched.dtype == np.float32
    np.testing.assert_allclose(original_norm, [5., 10.])
    np.testing.assert_allclose(actual_norm, target_norm)
    np.testing.assert_allclose(matched / actual_norm[:, None], source / original_norm[:, None])
    with pytest.raises(ValueError, match="positive"):
        match_norm(source, np.zeros_like(anchor))
