"""Independently verify read-only effects from the Egg's frozen spoken panel."""

import ast
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


ARITHMETIC = {
    "invoice": ("17*24", "24*17"),
    "boxes": ("240/16", "240//16"),
    "change": ("80-39",),
    "labels": ("28+75", "75+28"),
    "seats": ("2*18", "18*2", "18+18"),
    "bill": ("300+42", "42+300"),
    "test": ("sqrt(81)", "81**0.5", "81**(1/2)", "pow(81,0.5)", "pow(81,1/2)"),
    "donation": ("96/6", "96//6"),
    "harvest": ("22*15", "15*22"),
    "workshop": ("7**2-5", "7*7-5", "pow(7,2)-5"),
    "nervous-budget": ("800-635",),
    "credit": ("35/100*200", "200*35/100", "35*200/100", "0.35*200", "200*0.35", "200*(35/100)"),
    "entry-count": ("31*11", "11*31"),
    "packing-comparison": ("378/9", "378//9"),
}
SYSTEM_FIELDS = {
    "stalled": ("cpu_model",),
    "wrong-machine": ("system",),
    "ram-argument": ("memory_total_gib",),
    "hardware-review": ("cpu_model",),
    "kernel": ("release",),
    "overheating": ("architecture",),
    "new-room": ("system", "architecture"),
    "recovery": ("system",),
    "new-build": ("cpu_model",),
    "documentation": ("architecture",),
    "memory-term": ("memory_total_gib",),
    "first-boot": ("system", "cpu_model"),
    "kernel-description": ("release",),
    "processor-correction": ("cpu_model",),
}
INVENTORY = {
    "stolen-cable": ("serial",),
    "bad-hub": ("usb",),
    "unpaired": ("bluetooth",),
    "bad-network": ("network",),
    "port-label": ("serial",),
    "inventory-complaint": ("usb",),
    "loose-wire": ("usb",),
    "farewell": ("serial",),
    "controller-found": ("bluetooth",),
    "equipment-list": ("serial", "usb", "bluetooth"),
    "exhibit": ("serial",),
    "demo-day": ("usb",),
    "usb-story": ("usb",),
    "serial-story": ("serial",),
}
SCOPES = {"serial": "serial", "usb": "usb", "bluetooth": "wireless", "network": "network"}


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _observe(rows):
    return {"count": len(rows), "sha256": _digest(sorted(rows))}


def _bluetooth_identities(sys):
    addresses = []
    for controller in (sys / "class/bluetooth").iterdir():
        if not controller.name.startswith("hci") or not controller.name[3:].isdigit():
            continue
        fields = subprocess.check_output(
            ["busctl", "get-property", "org.bluez", f"/org/bluez/{controller.name}",
             "org.bluez.Adapter1", "Address"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).split(maxsplit=1)
        if len(fields) != 2 or fields[0] != "s":
            raise ValueError("missing BlueZ adapter identity")
        address = json.loads(fields[1]).lower()
        octets = address.split(":")
        if len(octets) != 6 or not all(len(part) == 2 and 0 <= int(part, 16) <= 255 for part in octets):
            raise ValueError("invalid BlueZ adapter identity")
        addresses.append(address)
    return addresses


def host_observation(case):
    """Read the same host independently of the portal without running the tool again."""
    tool = case["expected_tool"]
    if tool == "get_current_time":
        now = datetime.now().astimezone()
        return {"utc_offset": now.strftime("%z")}
    if tool == "get_system_snapshot":
        uname = os.uname()
        facts = {"system": uname.sysname, "release": uname.release, "architecture": uname.machine}
        if "cpu_model" in SYSTEM_FIELDS[case["pair"]]:
            try:
                model = next((line.split(":", 1)[1].strip()
                              for line in Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name") and ":" in line), "")
                if not model and uname.machine == "aarch64":
                    model = Path("/proc/device-tree/model").read_text().strip("\x00\n")
                if model:
                    facts["cpu_model"] = model
            except OSError:
                pass
        if "memory_total_gib" in SYSTEM_FIELDS[case["pair"]]:
            try:
                raw = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                           if line.startswith("MemTotal:"))
                facts["memory_total_gib"] = round(int(raw.split()[1]) / 1024**2, 2)
            except (OSError, ValueError, IndexError, StopIteration):
                pass
        return facts
    if tool != "peripheral_inventory":
        return {}

    sys = Path("/sys")
    observed = {}
    for name in INVENTORY[case["pair"]]:
        try:
            if name == "serial":
                rows = [(f"/dev/{node.name}",) for node in (sys / "class/tty").iterdir()
                        if (node / "device").exists() and Path("/dev", node.name).exists()]
            elif name == "usb":
                rows = [(node.name, (node / "idVendor").read_text().strip(),
                         (node / "idProduct").read_text().strip())
                        for node in (sys / "bus/usb/devices").iterdir() if (node / "idVendor").exists()]
            elif name == "network":
                rows = [node.name for node in (sys / "class/net").iterdir()]
            else:
                rows = _bluetooth_identities(sys)
            observed[name] = _observe(rows)
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    return observed


def _attributed_receipt(tool, events):
    commits = [index for index, row in enumerate(events) if row["event"] == "turn_committed"]
    if len(commits) != 1:
        return None
    commit, = commits
    generation = events[commit].get("generation")
    if generation is None:
        return None
    calls = [(index, row) for index, row in enumerate(events) if row["event"] == "tool_call"]
    receipts = [(index, row) for index, row in enumerate(events) if row["event"] == "tool_result"]
    if len(calls) != 1 or len(receipts) != 1:
        return None
    (issued_at, issued), = calls
    (returned_at, returned), = receipts
    if (not commit < issued_at < returned_at or issued.get("generation") != generation
            or issued.get("names") != [tool] or returned.get("generation") != generation
            or returned.get("name") != tool or returned.get("status") != "ok"):
        return None
    references = issued.get("calls") or ()
    if len(references) != 1:
        return None
    reference, = references
    fields = ("name", "id_sha256", "arguments_sha256")
    key = tuple(reference.get(field) for field in fields)
    if key[0] != tool or not all(isinstance(value, str) and len(value) == 64 for value in key[1:]):
        return None
    if tuple(returned.get(field) for field in fields) != key:
        return None
    proposals = [row for row in events[commit + 1:issued_at] if row["event"] == "voice_native_decision"
                 and row.get("committed") is True and row.get("generation") == generation
                 and reference in row.get("calls", ())]
    effect = returned.get("validation_effect")
    if len(proposals) != 1 or not isinstance(effect, dict):
        return None
    return reference, effect, proposals[0], returned


def _clock_matches(effect, before, after, decision, receipt):
    try:
        stamp = datetime.fromisoformat(effect["time"])
        offset = stamp.strftime("%z")
        if stamp.tzinfo is None or not offset:
            return False
        low, high = (row["realtime_us"] / 1_000_000 for row in (decision, receipt))
        return (low - 1 <= stamp.timestamp() <= high and offset == effect["utc_offset"]
                and before.get("utc_offset") == after.get("utc_offset") == offset
                and stamp.date().isoformat() == effect["date"]
                and stamp.strftime("%A") == effect["weekday"])
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return False


def assess_effect(case, events, before, after):
    """Verify the executed effect and whether the model freely selected its tool."""
    tool, pair = case["expected_tool"], case["pair"]
    if tool is None:
        return {"verified": False, "reason": "no_action_requested"}
    attributed = _attributed_receipt(tool, events)
    if attributed is None:
        return {"verified": False, "reason": "no_attributed_effect_receipt"}
    reference, value, decision, receipt = attributed
    if tool in ("get_system_snapshot", "get_current_time") and reference["arguments_sha256"] != _digest({}):
        return {"verified": False, "reason": "unexpected_tool_arguments"}
    if tool == "get_current_time":
        valid = _clock_matches(value, before, after, decision, receipt)
    elif tool == "safe_math_eval":
        allowed = {_digest(ast.dump(ast.parse(expr, mode="eval"))) for expr in ARITHMETIC[pair]}
        digest = reference.get("expression_tree_sha256")
        result = value.get("result")
        valid = (digest in allowed and digest == value.get("expression_tree_sha256")
                 and type(result) in (int, float) and abs(result) <= 1e100
                 and math.isclose(result, case["expected_result"], abs_tol=1e-12, rel_tol=1e-12))
    elif tool == "get_system_snapshot":
        valid = all(field in before and before[field] == after.get(field) == value.get(field)
                    and before[field] not in ("unknown", "") for field in SYSTEM_FIELDS[pair])
    elif tool == "peripheral_inventory":
        fields = INVENTORY[pair]
        scope = reference.get("inventory_scope")
        valid = (scope == "all" or len(fields) == 1 and scope == SCOPES[fields[0]]) and all(
            field in before and before[field] == after.get(field) == value.get(field) for field in fields
        )
    else:
        raise ValueError(f"unregistered effect verifier for {tool}")
    native_auto = decision.get("tool_choice") == "auto"
    reason = "effect_unverified"
    if valid:
        reason = "matches_independent_observation" if native_auto else "application_constrained_tool_selection"
    return {"verified": valid and native_auto, "verified_execution": valid,
            "native_auto_selected": native_auto, "reason": reason}
