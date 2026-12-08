from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from prepare_crema_strength_pairs import classify_pair
from prepare_vivae_strength_pairs import listener_pair


def test_crema_human_strength_can_reverse_the_actor_prompt():
    a = {"id": "low", "expected_emotion_levels": [67, 76, 72, 68, 75], "expected_emotion_agreement": .625}
    b = {"id": "high", "expected_emotion_levels": [37, 39, 26, 45, 48], "expected_emotion_agreement": .625}
    evidence = classify_pair(a, b)
    assert evidence["status"] == "directed" and evidence["stronger"] == "low"
    ambiguous = classify_pair(a, {**b, "expected_emotion_agreement": .5})
    assert ambiguous["status"] == "insufficient_expected_emotion_votes"


def test_vivae_retains_uncertainty_when_listener_experiments_disagree():
    a = {"id": "low", "speaker": "S01", "fold": "test", "emotion": "fear", "acted_intensity": "low",
         "listener_emotion_accuracy_pct": 80, "listener_intensity_mean": 4.0,
         "listener_intensity_by_experiment": {"Exp1": 4.0, "Exp3": 4.0}}
    b = {**a, "id": "moderate", "acted_intensity": "moderate", "listener_intensity_mean": 5.0,
         "listener_intensity_by_experiment": {"Exp1": 3.0, "Exp3": 7.0}}
    assert listener_pair(a, b)["status"] == "uncertain_intensity_order"
    recognized = {**b, "listener_intensity_by_experiment": {"Exp1": 4.8, "Exp3": 5.2}}
    assert listener_pair(a, recognized)["stronger"] == "moderate"
    assert listener_pair(a, {**recognized, "listener_emotion_accuracy_pct": 30})["status"] == "ambiguous_emotion"
