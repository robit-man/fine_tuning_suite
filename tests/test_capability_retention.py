import importlib
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
GATES = EXPERIMENT / "CONVERSATION_GATES.json"


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    return importlib.import_module("score_capability_retention")


def test_unreturned_cases_stay_in_denominator_and_do_not_tie(retention):
    gate = json.loads(GATES.read_text())["gates"]["capability_retention"]
    cases = {"a": {"cluster": "first"}, "b": {"cluster": "second"}, "c": {"cluster": "third"}}
    scores = retention.summarize(cases, {"a": True, "b": True}, {"a": True, "c": False}, gate)
    assert scores["registered"] == 3
    assert scores["observed_pairs"] == 1
    assert scores["candidate_pass_rate"] == pytest.approx(1 / 3)
    assert scores["possible_delta"] == pytest.approx([-2 / 3, 0])
    assert scores["result"] == "missing_paired_evidence"
    assert scores["confidence_interval"] is None


def test_few_identical_pairs_do_not_create_a_zero_width_release_interval(retention):
    gate = json.loads(GATES.read_text())["gates"]["capability_retention"]
    cases = {str(i): {"cluster": f"scenario-{i}"} for i in range(12)}
    passes = {key: True for key in cases}
    ties = retention.summarize(cases, passes, passes, gate)
    assert ties["paired_delta"] == 0
    assert ties["confidence_interval"][0] < -0.03
    assert ties["result"] == "non_inferiority_unproven"
    failures = retention.summarize(cases, passes, dict.fromkeys(cases, False), gate)
    assert failures["confidence_interval"][1] < -0.03
    assert failures["result"] == "regression_beyond_margin"


def test_arm_identity_and_input_are_bound_to_registered_receipts(retention, tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    parent_config = write("baseline-profile.json", {"backend": "baseline"})
    candidate_config = write("candidate-profile.json", {"backend": "candidate"})
    inventory = write("cohort.json", {"id": "case", "split": "test"})
    receipt = write("receipt.json", {"status": "completed"})
    cases = [{"id": "case", "cluster": "scenario", "input_sha256": "1" * 64}]
    registration = write("registration.json", {
        "scope": "development", "model": json.loads(GATES.read_text())["models"][1],
        "family": "native_tool_selection_and_arguments",
        "variant": "development_probe", "gates_sha256": retention.file_digest(GATES), "cases": cases,
        "source_evidence": {"cohort": {"path": inventory.name, "sha256": retention.file_digest(inventory)}},
        "configurations": {
            "parent": {"path": parent_config.name, "sha256": retention.file_digest(parent_config)},
            "candidate": {"path": candidate_config.name, "sha256": retention.file_digest(candidate_config)},
        },
    })
    row = {"id": "case", "input_sha256": cases[0]["input_sha256"], "passed": True,
           "receipt": {"path": receipt.name, "sha256": retention.file_digest(receipt)}}
    common = {"registration_sha256": retention.file_digest(registration), "cases": [row]}
    parent = write("parent.json", {**common, "configuration_sha256": retention.file_digest(parent_config)})
    candidate = write("candidate.json", {**common, "configuration_sha256": retention.file_digest(candidate_config)})
    assert retention.score(registration, GATES, parent, candidate)["result"] == "insufficient_independent_clusters"
    row["input_sha256"] = "2" * 64
    write(candidate.name, {**common, "configuration_sha256": retention.file_digest(candidate_config)})
    with pytest.raises(ValueError, match="unbound case"):
        retention.score(registration, GATES, parent, candidate)
    row["input_sha256"] = cases[0]["input_sha256"]
    write(candidate.name, {**common, "configuration_sha256": retention.file_digest(candidate_config)})
    original_inventory = inventory.read_text()
    inventory.write_text("changed cohort")
    with pytest.raises(ValueError, match="changed evidence"):
        retention.score(registration, GATES, parent, candidate)
    inventory.write_text(original_inventory)
    receipt.write_text("changed receipt")
    with pytest.raises(ValueError, match="changed evidence"):
        retention.score(registration, GATES, parent, candidate)
