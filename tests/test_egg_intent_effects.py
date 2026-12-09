import ast
from datetime import datetime
import json
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_effect_expectations_cover_the_frozen_positive_turns(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from egg_intent_effects import ARITHMETIC, INVENTORY, SYSTEM_FIELDS

    panel = json.loads((EXPERIMENT / "tool_intent_holdout.json").read_text())
    # The receipt-development run (a3fae4f) added pairs that are outside the frozen holdout.
    development = {"safe_math_eval": {"entry-count", "packing-comparison"},
                   "get_system_snapshot": {"kernel-description", "processor-correction"},
                   "peripheral_inventory": {"usb-story", "serial-story"}}
    for tool, inventory in (("safe_math_eval", ARITHMETIC), ("get_system_snapshot", SYSTEM_FIELDS),
                            ("peripheral_inventory", INVENTORY)):
        frozen = {row["id"] for row in panel if row["expected_tool"] == tool}
        assert inventory.keys() == frozen | development.get(tool, set())


def receipt_rows(tool, digest, payload, *, now=0, **fields):
    call = {"name": tool, "id_sha256": "1" * 64, "arguments_sha256": digest, **fields}
    return [
        {"event": "turn_committed", "generation": 2},
        {"event": "voice_native_decision", "committed": True, "generation": 2, "calls": [call],
         "realtime_us": now, "tool_choice": "auto"},
        {"event": "tool_call", "generation": 2, "calls": [call], "names": [tool]},
        {"event": "tool_result", "generation": 2, "status": "ok", **call, "validation_effect": payload,
         "realtime_us": now + 500_000},
    ]


def test_effect_requires_ordered_attribution_and_correct_arithmetic(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from egg_intent_effects import _digest, assess_effect

    def expression(value):
        return _digest(ast.dump(ast.parse(value, mode="eval")))

    tool = "safe_math_eval"
    case = {"expected_tool": tool, "pair": "invoice", "expected_result": 408}
    effect = {"result": 408, "expression_tree_sha256": expression("24*17")}
    events = receipt_rows(tool, _digest({"expression": "24*17"}), effect,
                          expression_tree_sha256=expression("24*17"))
    assert assess_effect(case, events, {}, {})["verified"]
    forced = [events[0], {**events[1], "tool_choice": "required"}, *events[2:]]
    assert assess_effect(case, forced, {}, {}) == {
        "verified": False, "verified_execution": True, "native_auto_selected": False,
        "reason": "application_constrained_tool_selection",
    }
    assert not assess_effect(case, [events[1], events[0], *events[2:]], {}, {})["verified"]
    assert not assess_effect(case, [*events[:3], {**events[-1], "arguments_sha256": "2" * 64}], {}, {})["verified"]
    effect["expression_tree_sha256"] = expression("408")
    assert not assess_effect(case, events, {}, {})["verified"]
    effect["expression_tree_sha256"] = expression("24*17")
    effect["result"] = 409
    assert not assess_effect(case, events, {}, {})["verified"]


def test_clock_effect_is_fresh_and_local(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from egg_intent_effects import _digest, assess_effect

    tool = "get_current_time"
    case = {"expected_tool": tool, "pair": "wrong-date"}
    stamp = datetime.fromisoformat("2026-12-06T12:01:15-08:00")
    effect = {"date": "2026-12-06", "time": stamp.isoformat(), "utc_offset": "-0800", "weekday": "Sunday"}
    events = receipt_rows(tool, _digest({}), effect, now=int(stamp.timestamp() * 1_000_000) + 200_000)
    observation = {"utc_offset": "-0800"}
    assert assess_effect(case, events, observation, observation)["verified"]
    assert not assess_effect(case, events, observation, {"utc_offset": "-0700"})["verified"]
    effect["date"] = "2026-12-05"
    assert not assess_effect(case, events, observation, observation)["verified"]


def test_host_and_peripheral_receipts_require_stable_independent_facts(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from egg_intent_effects import _digest, _observe, assess_effect

    tool = "get_system_snapshot"
    case = {"expected_tool": tool, "pair": "first-boot"}
    facts = {"system": "Linux", "architecture": "aarch64", "cpu_model": "Jetson"}
    events = receipt_rows(tool, _digest({}), {"system": "Linux"})
    assert not assess_effect(case, events, facts, facts)["verified"]
    events[-1]["validation_effect"]["cpu_model"] = "Jetson"
    assert assess_effect(case, events, facts, facts)["verified"]

    tool = "peripheral_inventory"
    case = {"expected_tool": tool, "pair": "bad-hub"}
    witness = {"usb": _observe([("1-1", "1234", "5678")])}
    other_device = {"usb": _observe([("1-2", "abcd", "0123")])}
    events = receipt_rows(tool, _digest({"scope": "usb"}), witness, inventory_scope="usb")
    assert assess_effect(case, events, witness, witness)["verified"]
    assert not assess_effect(case, events, witness, other_device)["verified"]
    assert not assess_effect(case, events, {}, {})["verified"]
