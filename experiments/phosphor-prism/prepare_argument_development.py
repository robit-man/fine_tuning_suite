"""Freeze independent literal-argument fixtures and verify their real Portal receipts."""

import argparse
from calendar import month_name
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets

import httpx
from num2words import num2words

from prepare_tool_horizon import operation, read, write
from score_tool_horizon import result_matches
from tool_horizon_portal import horizon_portal_listener, workspace_digests
from tool_horizon_recording import file_sha, write_json
from training_suite.models.native_turn import NativeToolCall
from training_suite.sophon_runtime import NativeToolResult, _tool_validators


LEDGERS = ("marigold-log", "clay-shelf", "harbor-chart", "quartz-case", "indigo-index", "porch-ledger",
           "elm-register", "winter-journal", "willow-memo", "brass-inventory", "maple-placard", "violet-roster")
LABELS = ("plum", "reed", "iris", "teal", "linen", "copper", "opal", "basil", "scarlet", "amber", "sage", "spruce")
READ_PAIRS = (("atlas-slip", "quarry-slip"), ("kiln-ticket", "loom-ticket"), ("meadow-note", "canyon-note"),
              ("easel-card", "mosaic-card"), ("ferry-stub", "tram-stub"), ("velvet-list", "satin-list"),
              ("orchid-pass", "tulip-pass"), ("terrace-tag", "balcony-tag"), ("paddock-form", "arena-form"),
              ("topaz-sheet", "garnet-sheet"), ("glade-record", "grove-record"), ("basalt-plan", "slate-plan"))
CONTENTS = ("the latch is narrow", "a spare spool arrived", "the courier left a key", "the sleeve is green",
            "the spare hinge is loose", "the lid is upstairs", "the canvas is folded", "a sample is still damp",
            "the wagon is empty", "a parcel is on the counter", "the ribbon is frayed", "the handle is warm")
OPERANDS = ((62, 17, 29), (83, 36, 41), (74, 34, 22), (97, 56, 24), (66, 15, 28), (58, 19, 37),
            (71, 24, 32), (89, 43, 27), (92, 46, 39), (63, 38, 13), (86, 29, 57), (77, 48, 26))
SPLITS = ("train",) * 6 + ("validation",) * 3 + ("development",) * 3
SCHEMA = "robit.phosphor-argument-development.v1"


def speak_path(stem):
    return stem.replace("-", " hyphen ") + " dot T X T"


def speak_date(value):
    return f"{month_name[value.month]} {num2words(value.day, to='ordinal')}, twenty {num2words(value.year % 100)}"


def speak_tag(label, number):
    return label + " " + " ".join(num2words(int(digit)) for digit in str(number))


def make_variants(group, split, family, direct, corrected, action, initial, end, spoken_facts, reply):
    quoted = ("For the dialogue rehearsal, tell me what this line asks for in plain words. "
              f'The character says, "{corrected}"')
    for variant, request in (("direct", direct), ("corrected", corrected), ("quoted", quoted)):
        do_action = variant != "quoted"
        yield {"id": f"arg-dev-{group}-{variant}", "group_id": f"arg-dev-{group}", "split": split,
               "horizon": "short", "template_cluster": family, "variant": variant,
               "initial_files": initial, "expected_files": end if do_action else initial,
               "turns": [{"prompt": request, "required": [action] if do_action else [],
                          "spoken_facts": spoken_facts if do_action else []}],
               "authored_reply": reply if do_action else "The line asks for " + {
                   "record_literal": "a workspace note with the corrected tag and date.",
                   "choose_filename": "the contents of the corrected file.",
                   "corrected_operand": "a calculation using the corrected amount.",
               }[family]}


def examples():
    for index, split in enumerate(SPLITS):
        stem = LEDGERS[index]
        path = stem + ".txt"
        current = date(2034 + index, index + 1, 14 + index)
        previous = date(2034 + index, index + 1, 16 + index)
        number = 41 + 2 * index
        tag = f"{LABELS[index].upper()}-{number}"
        current_spoken = speak_tag(LABELS[index], number)
        old_spoken = speak_tag(LABELS[(index + 1) % len(LABELS)], number + 3)
        content = f"{tag} | {current.isoformat()}"
        shape = f"Save one line in {speak_path(stem)}. Use the uppercase tag with a hyphen before the digits, " \
                "a space, a vertical bar, a space, and the ISO date. Leave off the final newline."
        direct = f"The tag is {current_spoken} and the date is {speak_date(current)}. {shape}"
        corrected = f"I had {old_spoken} for {speak_date(previous)}. Scratch that. " \
                    f"Use {current_spoken} and {speak_date(current)}. {shape}"
        yield from make_variants(f"record-{index:02d}", split, "record_literal", direct, corrected,
                                 write(path, content), {}, {path: content}, [tag, current.isoformat()],
                                 f"Saved {tag} for {speak_date(current)}.")

        old_stem, new_stem = READ_PAIRS[index]
        old_path, new_path = old_stem + ".txt", new_stem + ".txt"
        files = {old_path: CONTENTS[(index + 3) % len(CONTENTS)], new_path: CONTENTS[index]}
        direct = f"Read {speak_path(new_stem)} from the workspace and tell me what it says."
        corrected = f"Can you read {speak_path(old_stem)}? Wait, that's the wrong file. " \
                    f"Read {speak_path(new_stem)} instead and tell me what's written there."
        yield from make_variants(f"lookup-{index:02d}", split, "choose_filename", direct, corrected,
                                 read(new_path, files[new_path]), files, files, [CONTENTS[index]],
                                 CONTENTS[index].capitalize() + ".")

        total, old, actual = OPERANDS[index]
        expr = f"{total}-{actual}"
        direct = f"Start with {num2words(total)} and take away {num2words(actual)} using the calculator. Tell me what's left."
        corrected = f"Start with {num2words(total)}. I said take away {num2words(old)}. " \
                    f"Correction, take away {num2words(actual)}. Use the calculator and tell me what's left."
        yield from make_variants(f"subtract-{index:02d}", split, "corrected_operand", direct, corrected,
                                 operation("safe_math_eval", {"expression": expr}, number=total - actual),
                                 {}, {}, [str(total - actual)], f"There are {num2words(total - actual)} left.")


def canonical(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def audit_source(cases, intent_path, horizon_path):
    intent = json.loads(intent_path.read_text())
    horizon = json.loads(horizon_path.read_text())
    frozen = {canonical(row[field]) for row in intent for field in ("no_tool", "with_tool")}
    frozen.update(canonical(turn["prompt"]) for row in horizon for turn in row["turns"])
    paths = {path for row in horizon for key in ("initial_files", "expected_files") for path in row[key]}
    independent = {canonical(case["turns"][0]["prompt"]) for case in cases}
    if len(independent) != len(cases) or independent & frozen:
        raise ValueError("development prompts overlap the frozen intent or horizon inputs")
    if any(set(case["initial_files"]) & paths or set(case["expected_files"]) & paths for case in cases):
        raise ValueError("development workspace names overlap a frozen horizon case")


def dispatch_fixture(client, case_id, name, arguments, validators, receipts):
    validators[name].validate(arguments)
    before = len(receipts)
    response = client.post(f"/api/tools/{name}/call", json={"arguments": arguments})
    response.raise_for_status()
    if len(receipts) != before + 1 or receipts[-1]["status"] != "ok":
        raise ValueError(f"unexpected Portal receipt for {case_id} using {name}")
    call = NativeToolCall(f"call_{case_id}_{name}", name, arguments)
    data = dict(receipts[-1]["result"])
    if name == "workspace_file" and "path" in data:
        data["path"] = arguments["path"]
    return {"role": "assistant", "content": "", "tool_calls": [call.as_message_call()]}, NativeToolResult(call, "ok", data).as_message()


def verify_cases(cases, catalog, root):
    token = secrets.token_hex()
    validators = _tool_validators(catalog["tools"])
    oracles, training = [], []
    (root / "private-oracle-workspaces").mkdir(mode=0o700)
    with horizon_portal_listener(catalog, token) as (url, use_workspace), httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {token}"}, trust_env=False) as client:
        for case in cases:
            work = root / "private-oracle-workspaces" / case["id"]
            work.mkdir(mode=0o700)
            for path, text in case["initial_files"].items():
                (work / path).write_text(text)
            receipts = []
            turn = case["turns"][0]
            user = {"role": "user", "content": turn["prompt"]}
            final = {"role": "assistant", "content": case["authored_reply"]}
            row = {"id": case["id"], "group_id": case["group_id"], "split": case["split"], "request": turn["prompt"]}
            with use_workspace(work, receipts.append):
                if turn["required"]:
                    action, = turn["required"]
                    name, args = action["tool"], action["arguments"]
                    history = [user]
                    if name == "workspace_file":
                        discovery, available = dispatch_fixture(client, case["id"], "tool_search", {"family": "filesystem"},
                                                                 validators, receipts)
                        result = receipts[-1]["result"]
                        if not result.get("allowlisted_only") or name not in result.get("available_tools", ()):
                            raise ValueError(f"the Portal discovery receipt did not expose {name}")
                        row["first"] = [*history, discovery]
                        history.extend((discovery, available))
                    native, reply = dispatch_fixture(client, case["id"], name, args, validators, receipts)
                    if not result_matches(action, receipts[-1]):
                        raise ValueError(f"the actual Portal provider did not produce the requested fixture effect: {case['id']}")
                    row["action" if name == "workspace_file" else "first"] = [*history, native]
                    row["close"] = [*history, native, reply, final]
                else:
                    row["conversation"] = [user, final]
            actual = workspace_digests(work)
            wanted = {name: sha256(text.encode()).hexdigest() for name, text in case["expected_files"].items()}
            if actual != wanted:
                raise ValueError(f"independent workspace verification failed: {case['id']}")
            training.append(row)
            oracles.append({"id": case["id"], "verified_files_sha256": actual, "oracle_dispatch_receipts": receipts})
    return oracles, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "frozen-intent", "frozen-horizon", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cases = list(examples())
    audit_source(cases, args.frozen_intent, args.frozen_horizon)
    args.out.mkdir(mode=0o700)
    catalog = json.loads(args.catalog.read_text())
    oracle, targets = verify_cases(cases, catalog, args.out)
    write_json(args.out / "cases.json", cases)
    write_json(args.out / "caller-prompts.json", [{"id": row["id"], "turns": [row["turns"][0]["prompt"]]} for row in cases])
    write_json(args.out / "provider-oracle.json", oracle)
    counts = dict(Counter(case["split"] for case in cases))
    write_json(args.out / "supervision.json", {"schema": SCHEMA, "origin": "independently authored development fixtures",
                                             "receipt_evidence": "scripted requests to the actual workspace Portal provider",
                                             "catalog_sha256": file_sha(args.catalog), "tools": catalog["tools"], "rows": targets})
    write_json(args.out / "manifest.json", {"schema": SCHEMA, "counts": counts, "groups": len({case["group_id"] for case in cases}),
                                           "source_sha256": file_sha(Path(__file__)),
                                           "excluded_intent_sha256": file_sha(args.frozen_intent),
                                           "excluded_horizon_sha256": file_sha(args.frozen_horizon),
                                           "files": {name: file_sha(args.out / name) for name in (
                                               "cases.json", "caller-prompts.json", "provider-oracle.json", "supervision.json")}})
    print(json.dumps({"groups": len(cases) // 3, "cases": len(cases), "splits": counts,
                      "verified_effect_cases": sum(bool(row["oracle_dispatch_receipts"]) for row in oracle),
                      "verified_provider_dispatches": sum(len(row["oracle_dispatch_receipts"]) for row in oracle)}))


if __name__ == "__main__":
    main()
