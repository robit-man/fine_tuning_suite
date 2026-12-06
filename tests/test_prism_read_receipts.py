from collections import Counter
import json
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_read_receipt_cases_keep_results_linked_and_fixture_groups_disjoint(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from prism_read_receipt_trajectories import REQUESTS, examples

    class Recorder:
        def validate(self, value):
            assert isinstance(value, dict)

    cases = list(examples(dict.fromkeys(REQUESTS, Recorder())))
    assert Counter(row["split"] for row in cases) == {"train": 24, "validation": 12, "holdout": 12}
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
