"""Create disjoint read-only receipt supervision on the production tool schemas."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import operator
from pathlib import Path

from training_suite.datasets.sophon_tool_trajectories import json_bytes, sha256
from training_suite.models.native_turn import NativeToolCall
from training_suite.sophon_runtime import NativeToolResult, _tool_validators


SCHEMA = "robit.prism-read-receipt-trajectories.v1"
SPLITS = ("train",) * 4 + ("validation",) * 2 + ("holdout",) * 2
REQUESTS = {
    "get_current_time": (
        "Look at the machine clock. What minute of the hour are we on?",
        "Read the local hour and minute from the computer for my note.",
        "Check your clock and tell me the weekday it shows.",
        "Can we put the correct local date on this? Read it from the clock.",
        "Use the clock on this machine and read out the day of the week.",
        "Glance at the computer clock for me. What's the local time to the minute?",
        "I need the day and month on the label. Read the date from the computer.",
        "Say the weekday on the machine's clock so I can log it.",
    ),
    "safe_math_eval": (
        "Can you check nineteen plus twenty-six with the calculator?",
        "Each basket holds fourteen. Calculate the total for seven baskets.",
        "The counter started at eighty-one. Work out what remains after subtracting twenty-three.",
        "Check nine sets of seventeen with the calculator and say the total.",
        "What's the result if you subtract eighteen from seventy-three? Use the calculator.",
        "I have twelve bundles of eleven. Check the number with the calculator.",
        "Please add forty-four and sixty-seven using the calculator.",
        "Five trays hold thirteen each. Work out the total with the calculator.",
    ),
    "get_system_snapshot": (
        "Check the machine's specifications and read its processor architecture.",
        "Pull up the host information and give me the amount of system memory.",
        "Could you read the kernel release from the running host's system snapshot?",
        "Find out how many logical processors the machine reports.",
        "Look up the operating system in this host's own snapshot.",
        "Read the architecture from the host specs for the installation notes.",
        "What kernel release is actually running? Use the system snapshot.",
        "Use this host's specs and tell me the logical processor count.",
    ),
    "peripheral_inventory": (
        "Look at the serial inventory and read the device paths you find.",
        "Use the USB inventory to tell me which device the machine sees.",
        "Check the host's network inventory and name the visible interfaces.",
        "Take a passive inventory of the Bluetooth controllers and report what you see.",
        "Please read the physical serial port paths from the live inventory.",
        "Check the USB device inventory. I just need the attached device name.",
        "What Bluetooth controllers show up in the existing inventory?",
        "Get the visible interface names from the current network inventory.",
    ),
}
CONVERSATION = (
    ("Make up a line where someone asks a friend what day it is.", "Hey, what day is it?"),
    ("Say the phrase check the clock, with a bit more urgency.", "Check the clock!"),
    ("Would what day is it sound more natural than what weekday is it?", "Yes, what day is it sounds more natural."),
    ("I'm writing a scene about a fast clock. What's a good short opening?",
     "The clock was already three minutes ahead."),
    ("Repeat seven times eleven, word for word.", "Seven times eleven."),
    ("Give me a line for a character who hates doing sums in their head.",
     "Hang on. Let me get my calculator."),
    ("I'm after a word for someone who likes collecting calculators.", "I'd say calculator collector."),
    ("Say please add the numbers, as if you're talking to a friend.",
     "Hey, could you add those numbers for me?"),
    ("Write a line where someone asks an engineer to check the host specs.",
     "Can you pull up the host specs for me?"),
    ("What does processor architecture mean in ordinary language?",
     "It's the design that determines which instructions the processor understands."),
    ("Say kernel release twice as a pronunciation example.", "Kernel release. Kernel release."),
    ("Describe what a system snapshot generally contains.",
     "It summarizes details like the operating system, processor, and memory."),
    ("How would you ask a roommate to check whether a cable is plugged in?",
     "Hey, is the cable plugged in on your side?"),
    ("Give me a pretend one-line warning about a missing USB device.",
     "The recorder can't see the USB drive."),
    ("Explain what a Bluetooth controller does in a sentence.",
     "It handles the device's Bluetooth radio and connections."),
    ("I found an old serial cable in a drawer. Any idea what it might have been for?",
     "It might have connected a modem, a console, or some older lab equipment."),
)
VALIDATION_PERIPHERALS = (
    "Check the serial devices and tell me what you find.",
    "Look at the USB list. What is plugged in?",
    "Look up the network interfaces and read their names.",
    "Tell me which Bluetooth controller is listed.",
)


def clock(index):
    day = datetime(2027, 4, 11, 7, 13, tzinfo=timezone(timedelta(hours=-7))) + timedelta(
        days=index * 3, hours=index, minutes=index * 4,
    )
    fields = {"date": day.date().isoformat(), "time": day.isoformat(timespec="seconds"),
              "weekday": day.strftime("%A"), "utc_offset": day.strftime("%z"), "timezone": "PDT",
              "formatted_date": f"{day:%A, %B} {day.day}, {day.year}"}
    if index == 0:
        answer = f"It's {day.minute} minutes past the hour."
    elif index in (1, 5):
        answer = f"It's {day:%I:%M %p} local time."
    elif index in (2, 4, 7):
        answer = f"It's {fields['weekday']}."
    else:
        answer = f"It's {fields['formatted_date']}."
    return {}, fields, answer


def arithmetic(index):
    left, symbol, right = ((19, "+", 26), (14, "*", 7), (81, "-", 23), (9, "*", 17),
                           (73, "-", 18), (12, "*", 11), (44, "+", 67), (5, "*", 13))[index]
    expression = f"{left} {symbol} {right}"
    result = {"+": operator.add, "*": operator.mul, "-": operator.sub}[symbol](left, right)
    return {"expression": expression}, {"expression": expression, "result": result, "engine": "bounded_ast"}, f"It's {result}."


def system(index):
    architecture = "aarch64" if index % 2 else "x86_64"
    release = f"6.8.{45 + index}-generic"
    memory = (16, 32, 48, 64)[index % 4]
    logical = 4 + 2 * index
    data = {"platform": {"system": "Linux", "release": release, "architecture": architecture},
            "cpu": {"model": "Fixture processor", "logical_cpus": logical}, "memory": {"total_gib": memory}}
    replies = (f"The host reports {architecture}.", f"It reports {memory} gibibytes of system memory.",
               f"The kernel release is {release}.", f"It reports {logical} logical processors.",
               "It's running Linux.", f"The architecture is {architecture}.",
               f"The kernel release is {release}.", f"It reports {logical} logical processors.")
    return {}, data, replies[index]


def peripheral(index):
    scope = ("serial", "usb", "network", "wireless", "serial", "usb", "wireless", "network",
             "serial", "usb", "network", "wireless")[index]
    def command(output):
        return {"status": "ok", "exit_code": 0, "output": output, "truncated": False}

    if scope == "serial":
        device = f"/dev/ttyACM{index // 2}"
        result, answer = {"serial": [{"device": device}]}, f"It sees {device}."
    elif scope == "usb":
        name = "Lab keypad" if index == 1 else "Desk audio interface"
        result = {"usb": [{"usb_path": "1-2", "idVendor": "1234", "idProduct": "5678", "product": name}]}
        answer = f"It sees the {name.lower()}."
    elif scope == "wireless":
        name = f"Fixture radio {index}"
        result = {"bluetooth_controllers": command(f"Controller 02:00:00:00:00:{index:02X} {name}\n")}
        answer = f"There's one controller, listed as {name}."
    else:
        names = ["lo", "enp2s0" if index == 2 else "wlp3s0"]
        result = {"network": command(json.dumps([{"ifname": name} for name in names]))}
        answer = f"It sees {names[0]} and {names[1]}."
    return {"scope": scope}, result, answer


def case(tool, validators, index, split, prompt, implementation):
    name = f"{tool}-{index}"
    arguments, data, answer = implementation(index)
    validators[tool].validate(arguments)
    call = NativeToolCall(f"call_{name}", tool, arguments)
    base = [{"role": "user", "content": prompt}]
    native = {"role": "assistant", "content": "", "tool_calls": [call.as_message_call()]}
    receipt = NativeToolResult(call, "ok", data).as_message()
    return {"id": name, "group_id": name, "split": split, "request": prompt,
            "first": [*base, native], "close": [*base, native, receipt, {"role": "assistant", "content": answer}]}


def examples(validators):
    implementations = (clock, arithmetic, system, peripheral)
    for (tool, prompts), implementation in zip(REQUESTS.items(), implementations, strict=True):
        for index, (split, prompt) in enumerate(zip(SPLITS, prompts, strict=True)):
            yield case(tool, validators, index, split, prompt, implementation)
    for index, prompt in enumerate(VALIDATION_PERIPHERALS, start=len(SPLITS)):
        yield case("peripheral_inventory", validators, index, "validation", prompt, peripheral)
    for index, (prompt, reply) in enumerate(CONVERSATION):
        name = f"conversation-{index}"
        split = ("train", "train", "validation", "holdout")[index % 4]
        yield {"id": name, "group_id": name, "split": split, "request": prompt, "conversation": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": reply},
        ]}


def build(catalog, holdout, output):
    source = catalog.read_bytes()
    tools = json.loads(source)["tools"]
    rows = list(examples(_tool_validators(tools)))
    excluded = {row[field].strip().casefold() for row in json.loads(holdout.read_text())
                for field in ("no_tool", "with_tool")}
    prompts = {row["request"].strip().casefold() for row in rows}
    if len(prompts) != len(rows) or prompts & excluded:
        raise ValueError("read-receipt requests overlap the registered panel or one another")
    manifest = {"schema": SCHEMA, "origin": "authored synthetic requests and deterministic read-only receipt fixtures",
                "catalog_sha256": sha256(source), "registered_holdout_sha256": sha256(holdout.read_bytes()),
                "counts": dict(Counter(row["split"] for row in rows)), "tools": tools, "rows": rows}
    with output.open("xb") as stream:
        stream.write(json_bytes(manifest) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for file in ("catalog", "holdout", "output"):
        parser.add_argument(f"--{file}", type=Path, required=True)
    args = parser.parse_args()
    build(args.catalog, args.holdout, args.output)
