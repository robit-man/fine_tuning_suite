import importlib
import json
from pathlib import Path

import pytest


def test_prism_preference_comparison_retains_paired_scenario_flips(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    scorer = importlib.import_module("compare_prism_preference_validation")
    fit, packed = tmp_path / "fit", tmp_path / "packed"
    fit.mkdir()
    packed.mkdir()
    sources = [{"id": f"{group}-{intent}", "split": "validation", "group": group, "preferred_intent": intent}
               for group in ("map", "clock") for intent in scorer.INTENTS]
    targets = packed / "preference-targets.jsonl"
    targets.write_text("".join(json.dumps(row) + "\n" for row in sources))
    baseline = {name: loss for row in sources for name, loss in (
        (row["id"], 1.), (row["id"] + "/rejected", 2. if row["preferred_intent"] == "action" else .5))}
    recipe = fit / "recipe.json"
    recipe.write_text(json.dumps({"targets_sha256": scorer.file_digest(targets), "validation": sorted(baseline),
                                  "updates": [1, 2]}))
    recipe_sha = scorer.file_digest(recipe)
    (fit / "reference.json").write_text(json.dumps({"recipe_sha256": recipe_sha, "gpu_uuid": "control", "nll": baseline}))
    for arm in scorer.ARMS:
        directory = fit / arm
        directory.mkdir()
        artifact = directory / "attention.safetensors"
        artifact.write_bytes(arm.encode())
        losses = dict(baseline)
        if arm == "dpo":
            losses.update({"map-non_action/rejected": 2., "clock-action/rejected": .5})
        (directory / "summary.json").write_text(json.dumps({
            "arm": arm, "recipe_sha256": recipe_sha, "gpu": "control", "updates": 2,
            "adapter_sha256": scorer.file_digest(artifact), "validation_loss_before": baseline,
            "validation_loss_after": losses,
        }))
    result = scorer.compare(fit, packed)["arms"]
    dpo = result["dpo"]["all"]
    assert (dpo["pairs"], dpo["paired_scenarios"], dpo["gains"], dpo["losses"], dpo["paired_delta"]) == (4, 2, 1, 1, 0)
    assert result["dpo"]["by_intent"]["action"]["losses"] == 1
    assert result["dpo"]["by_intent"]["non_action"]["gains"] == 1
    lower, upper = result["dpo-ln"]["all"]["confidence_interval"]
    assert lower < 0 < upper

    (fit / "dpo-ln" / "attention.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the frozen validation set or artifact"):
        scorer.compare(fit, packed)
