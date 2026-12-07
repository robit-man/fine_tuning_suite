import importlib
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    return importlib.import_module("ornith_spoken_scope_development")


def test_study_keeps_scope_pairs_together_and_balances_arm_order(study, tmp_path):
    scenes = EXPERIMENT / "ornith_spoken_scope_development.tsv"
    cases, blocks = study.freeze(scenes, [])
    lookup = {case["id"]: case for case in cases}
    assert len(lookup) == 40
    for index in range(len(study.ARMS)):
        assert {block["arm_order"][index] for block in blocks} == set(study.ARMS)
    for block in blocks:
        members = [lookup[identity] for identity in block["case_ids"]]
        assert {case["variant"] for case in members} == {*study.SCOPES, "direct"}
        assert len({case["group_id"] for case in members}) == 5
        assert len(members) == 10

    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([{"non_action": cases[0]["turns"][0]["prompt"].upper()}]))
    with pytest.raises(ValueError, match="overlapping spoken prompt"):
        study.freeze(scenes, [prior])


def test_unresolved_negative_does_not_count_as_abstention(study):
    cases = [{"id": str(index), "group_id": str(index), "turns": [{"required": []}]} for index in range(2)]

    def row(*, dispatched=False, abstained=False):
        return {"recorded": True, "raw_committed_dispatches": ["safe_math_eval"] if dispatched else [],
                "raw_precommit_dispatches": [], "verified_negative_abstention": abstained}

    parent = {"0": row(dispatched=True), "1": row(abstained=True)}
    candidate = {"0": row(abstained=True), "1": row()}
    result = study.paired(cases, parent, candidate, positive=False)
    assert result["registered"] == result["matched_captures"] == 2
    assert result["matched_outcomes"] == result["parent_only"] == 1
    assert result["paired_delta"] is None
    candidate["1"] = row(abstained=True)
    assert study.paired(cases, parent, candidate, positive=False)["paired_delta"] == -.5
