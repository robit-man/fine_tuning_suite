from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_read_receipt_cases_keep_results_linked_and_fixture_groups_disjoint(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from prism_read_receipt_trajectories import REQUESTS, examples

    class Recorder:
        def validate(self, value):
            assert isinstance(value, dict)

    cases = list(examples(dict.fromkeys(REQUESTS, Recorder())))
    assert Counter(row["split"] for row in cases) == {"train": 24, "validation": 16, "holdout": 12}
    assert len({row["group_id"] for row in cases}) == len(cases)
    assert len({row["request"] for row in cases}) == len(cases)
    for case in cases:
        if "conversation" in case:
            assert [row["role"] for row in case["conversation"]] == ["user", "assistant"]
            continue
        request, native_call, receipt, reply = case["close"]
        call, = native_call["tool_calls"]
        assert [request, native_call] == case["first"]
        assert receipt["tool_call_id"] == call["id"]
        assert json.loads(receipt["content"])["status"] == "ok"
        assert reply["content"] and "tool_calls" not in reply


def test_read_schedule_preserves_every_existing_rehearsal_slot(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from fit_prism_receipt_adapter import READ_RECEIPT_CYCLE, mix_read_receipt_cycle

    rehearsal = tuple(f"previous_{index}" for index in range(24))
    result = mix_read_receipt_cycle(rehearsal)
    assert tuple(kind for kind in result if kind not in READ_RECEIPT_CYCLE) == rehearsal
    assert Counter(kind for kind in result if kind in READ_RECEIPT_CYCLE) == dict.fromkeys(READ_RECEIPT_CYCLE, 2)


def test_acoustic_admission_requires_validation_evidence_for_each_family(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from fit_prism_receipt_adapter import read_receipt_admission, sha
    from prism_read_receipt_trajectories import REQUESTS, SCHEMA, examples
    from training_suite.sophon_runtime import _tool_validators

    tools = [{"type": "function", "function": {"name": family, "parameters": {"type": "object"}}}
             for family in REQUESTS]
    rows = list(examples(_tool_validators(tools)))
    args = SimpleNamespace(read_receipt_data=tmp_path / "data.json", read_receipt_renders=tmp_path / "renders.json",
                           read_receipt_screen=tmp_path / "screen.json")
    args.read_receipt_data.write_text(json.dumps({"schema": SCHEMA, "rows": rows, "tools": tools}))
    media = {}
    for row in rows:
        audio = tmp_path / (row["id"] + ".wav")
        audio.write_text(row["id"])
        media[row["id"]] = {"waveform": audio.name, "waveform_sha256": sha(audio)}
    digest = sha(args.read_receipt_data)
    args.read_receipt_renders.write_text(json.dumps({"source_sha256": digest, "recordings": media}))
    outcome = {key: {"number_normalized_word_error_rate": 0, "waveform_sha256": value["waveform_sha256"]}
               for key, value in media.items()}
    report = {"source_sha256": digest, "renders_sha256": sha(args.read_receipt_renders), "outcomes": outcome}
    args.read_receipt_screen.write_text(json.dumps(report))
    _, admitted, _ = read_receipt_admission(args, tools)
    assert len(admitted) == 40
    assert not any(row["id"] in admitted for row in rows if row["split"] == "holdout")
    for row in rows:
        if row["split"] == "validation" and row["id"].startswith("peripheral_inventory-"):
            outcome[row["id"]]["number_normalized_word_error_rate"] = 0.2
    args.read_receipt_screen.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="acoustic coverage missing in validation"):
        read_receipt_admission(args, tools)
