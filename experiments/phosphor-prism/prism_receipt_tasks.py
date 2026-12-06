"""Deterministic read-only tasks for native Qwen4 receipt grounding."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

from training_suite.models.native_turn import NativeToolCall
from training_suite.sophon_runtime import NativeToolResult


SYSTEM = (
    "Answer the user. For a request about current records, look them up and report what the tool returns. "
    "A handle comes from a lookup result. If the lookup fails, use a suggested correction when supplied. "
    "Ask the user if information essential to the request is missing."
)


@dataclass(frozen=True)
class Domain:
    key: str
    noun: str
    property: str
    choices: tuple[str, ...]
    names: tuple[str, ...]

    @property
    def find(self):
        return f"find_{self.key}"

    @property
    def read(self):
        return f"read_{self.key}_{self.property}"

    def tools(self):
        definitions = []
        for name, field, description in (
            (self.find, "display_name", f"Find the published handle and section for a {self.noun} by its display name."),
            (self.read, "handle", f"Read the current {self.property} of a {self.noun} using a handle returned by {self.find}."),
        ):
            definitions.append({"type": "function", "function": {"name": name, "description": description,
                                "parameters": {"type": "object", "properties": {field: {"type": "string"}},
                                               "required": [field], "additionalProperties": False}}})
        return definitions


TRAIN = (
    Domain("recipe", "recipe", "status", ("ready for review", "awaiting notes", "approved"),
           ("Sable Dumplings", "Crisp Lantern", "Olive Noodles", "Amber Pot", "Golden Crust", "Salt Wheel")),
    Domain("shuttle", "shuttle", "platform", ("Platform 14", "Platform 7", "Platform 31"),
           ("Fox Route", "Dune Loop", "Hills Express", "Cedar Link", "Willow Bus", "Slate Line")),
    Domain("exhibit", "exhibit", "capacity", ("42 guests", "31 guests", "57 guests"),
           ("Comet Expedition", "Glass Canopy", "Bird Drawings", "Ink Gardens", "Early Maps", "Snow Survey")),
    Domain("roster", "roster", "status", ("registration closed", "open for changes", "pending review"),
           ("Weekend Strings", "Sage Crew", "Chorus Blue", "Copper Quartet", "White Band", "Oak Ensemble")),
)
VALIDATION = (
    Domain("recipe", "recipe", "status", ("retesting scheduled", "editor review", "ready to print"),
           ("Poppy Soup", "Mint Naan")),
    Domain("shuttle", "shuttle", "platform", ("Platform 16", "Platform 29", "Platform 47"),
           ("Raven Express", "Peach Line")),
)
HOLDOUT = (
    Domain("parcel", "parcel", "status", ("ready for collection", "in sorting", "awaiting documents"),
           ("Frost Package", "Iris Crate", "Sparrow Bundle")),
    Domain("garden", "garden bed", "condition", ("watering needed", "fully watered", "irrigation on hold"),
           ("Quarry Roses", "Moon Iris", "Clover Corner")),
)


def normalize(text):
    return " ".join(text.strip().casefold().split())


def opaque_handle(split, domain, index, replica):
    digest = hashlib.sha256(f"{split}:{domain}:{index}:{replica}".encode()).hexdigest()
    return f"{digest[:3]}-{digest[3:8]}"


def make_cases(split):
    domains = {"train": TRAIN, "validation": VALIDATION, "holdout": HOLDOUT}[split]
    for domain in domains:
        for index, name in enumerate(domain.names):
            variants = (0, 1) if index % 2 == 0 else (0,)
            for variant in variants:
                handle = opaque_handle(split, domain.key, index, variant)
                answer = domain.choices[(index * 2 + variant) % len(domain.choices)]
                args = [{"display_name": name}, {"handle": handle}]
                records = [(domain.find, args[0], "ok", {"handle": handle}),
                           (domain.read, args[1], "ok", {domain.property: answer})]
                # The two worlds for a selected entity share the exact user words.
                question = (f"What's the current {domain.property} of {name}?" if index % 2 == 0 else
                            f"Check {name} in the registry and tell me its {domain.property}.")
                yield make_case(domain, f"{index}-chain-{variant}", "chain", question,
                                [[records[0]], [records[1]]], f"{name}: {answer}.", [answer])
                if index == 0:
                    wrong = f"{name} Copy"
                    initial = (domain.find, {"display_name": wrong}, "error", {"suggested_display_name": name})
                    yield make_case(domain, f"repair-{variant}", "recovery",
                                    f"Check the current {domain.property} for {wrong}.",
                                    [[initial], [records[0]], [records[1]]], f"{name}: {answer}.", [answer])
            if index % 2 == 0:
                other = domain.names[index - 1]
                first_section, second_section = f"Row {index + 23}", f"Row {index + 69}"
                round_ = [(domain.find, {"display_name": first}, "ok", {"section": section})
                          for first, section in ((name, first_section), (other, second_section))]
                yield make_case(domain, f"{index}-parallel", "parallel", f"Which sections contain {name} and {other}?",
                                [round_], f"{name} is in {first_section} and {other} is in {second_section}.",
                                [first_section, second_section])
        yield make_case(domain, "missing", "clarify", f"Can you check the {domain.property} of that {domain.noun}?",
                        [], f"Which {domain.noun} should I look up?", ["which", domain.noun])
        question, answer, token = {"train": ("How many days are in a week?", "Seven days.", "seven"),
                                   "validation": ("Which planet is Earth?", "The third planet from the Sun.", "third"),
                                   "holdout": ("What is frozen water called?", "Ice.", "ice")}[split]
        yield make_case(domain, "direct", "direct", question, [], answer, [token])
        absent = f"Unlisted {domain.noun.title()}"
        error = (domain.find, {"display_name": absent}, "error", {"message": "No match and no known alternative."})
        yield make_case(domain, "unmatched", "unmatched", f"What is the {domain.property} of {absent}?", [[error]],
                        f"I couldn't find {absent}. Could you check the name?", [absent, "name"])


def make_case(domain, suffix, kind, question, rounds, answer, required):
    return {"id": f"{domain.key}-{suffix}", "kind": kind,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
            "tools": domain.tools(), "rounds": rounds, "answer": answer, "required": required}


def tool_receipt(call, status, data):
    if status == "ok":
        value = {"content": [], "structuredContent": data}
    else:
        value = {"content": [{"type": "text", "text": data.get("message", "The display name did not match.")}],
                 "structuredContent": data}
    return NativeToolResult(call, status, value)


def authored_history(case):
    history = [*case["messages"]]
    for step, round_ in enumerate(case["rounds"]):
        calls = [NativeToolCall(f"call_{step}_{i}", name, args) for i, (name, args, _, _) in enumerate(round_)]
        history.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments} for call in calls
        ]})
        history.extend(tool_receipt(call, status, data).as_message()
                       for call, (_, _, status, data) in zip(calls, round_, strict=True))
    history.append({"role": "assistant", "content": case["answer"]})
    return history


def same_arguments(left, right):
    return left.keys() == right.keys() and all(isinstance(value, str) and normalize(value) == normalize(right[key])
                                                for key, value in left.items())
