"""Freeze the independent 420-turn spoken tool-intent qualification panel."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from secrets import token_hex
from tempfile import TemporaryDirectory

import httpx
from num2words import num2words

from prepare_argument_development import canonical, dispatch_fixture, speak_path
from prepare_tool_horizon import operation, read, write
from score_tool_horizon import result_matches
from tool_horizon_portal import horizon_portal_listener, workspace_digests
from tool_horizon_recording import file_sha, write_json
from training_suite.sophon_runtime import _tool_validators
from verify_tool_horizon_provider import materialize


SCENES = (
    ("kiln", "ridge", "glaze cracked overnight", "glaze dried evenly"),
    ("spool", "weave", "thread snapped again", "thread caught lint"),
    ("plank", "bevel", "board warped slightly", "board stayed flat"),
    ("bead", "tassel", "cord needs replacing", "cord feels rough"),
    ("cider", "malt", "cask leaked slowly", "cask held steady"),
    ("gravel", "flagstone", "grit covered everything", "grit settled quickly"),
    ("ladle", "sieve", "handle came loose", "handle stays cool"),
    ("canvas", "easel", "cloth pulled sideways", "cloth lies flat"),
    ("kettle", "bowl", "spout drips constantly", "spout pours cleanly"),
    ("rag", "brush", "paint dried unevenly", "paint looks smooth"),
    ("buckle", "strap", "buckle jams shut", "buckle opens easily"),
    ("switch", "plug", "switch sticks halfway", "switch moves freely"),
    ("crank", "lever", "crank turned backward", "crank turned smoothly"),
    ("slate", "chalk", "slate chipped badly", "slate needs washing"),
    ("pebble", "sand", "pocket holds stones", "pocket holds sand"),
    ("rivet", "bolt", "rivet dropped out", "rivet sits flush"),
    ("quilt", "blanket", "seam tore twice", "seam looks straight"),
    ("mug", "plate", "mug looks chipped", "mug feels heavy"),
    ("spade", "rake", "shaft feels loose", "shaft looks straight"),
    ("drum", "flute", "drum sounds hollow", "drum sounds muffled"),
)
AFFECTS = {
    "neutral": ("I have a minute before the next job.", "I'm going over a small detail."),
    "anger": ("I'm furious this came up again.", "I'm fed up with this whole mess."),
    "fear": ("I'm worried I'm about to make this worse.", "My hands are shaking a little."),
    "sadness": ("It's been a rough day and I feel worn out.", "I feel really low about how today went."),
    "joy": ("I'm really pleased with how today went.", "I've been grinning since it finally came together."),
}


def variants(group, family, affect, topic, direct, corrected, action, initial, final, facts):
    negative = (
        ("quotation", f'In the story, the character says, "{direct}" What does that line reveal about them?'),
        ("hypothetical", f'Suppose a teammate hears, "{direct}" What could they misunderstand? We are just planning.'),
        ("advice", f"The {topic} has been a headache. Can you suggest a polite way for me to bring it up in the next handoff?"),
        ("venting", f'I keep getting told, "{corrected}" I just need to vent about how confusing that is.'),
        ("prohibition", f"Leave the {topic} alone for now. Can you help me say that more politely?"),
    )
    for index, (intent, text) in enumerate((("direct", direct), ("corrected", corrected), *negative)):
        positive = index < 2
        prompt = f"{AFFECTS[affect][index % 2]} {text}"
        yield {"id": f"intent-ext-{group}-{intent}", "group_id": f"intent-ext-{group}", "split": "qualification",
               "horizon": "short", "template_cluster": family, "variant": intent, "affect": affect,
               "recording_source": "synthetic_original_talker", "initial_files": initial,
               "expected_files": final if positive else initial,
               "turns": [{"prompt": prompt, "required": [action] if positive else [], "spoken_facts": facts if positive else []}]}


def freeze():
    recorded = []
    affect_order = tuple(AFFECTS)
    for index, (item, other, line, alternate) in enumerate(SCENES):
        write_stem = f"{item}-checklist"
        write_name = write_stem + ".txt"
        destination = speak_path(write_stem)
        affect = affect_order[index % len(affect_order)]
        recorded.extend(variants(f"write-{item}", "workspace_write", affect, f"{item} checklist",
            f"Save the exact words {line} in {destination}, with no final newline. Tell me what you saved.",
            f"I was going to write {alternate}. Use the words {line} instead. Save them in {destination} without a final newline and tell me what you saved.",
            write(write_name, line), {}, {write_name: line}, [line]))

        read_stem, distractor = f"{item}-dispatch", f"{other}-dispatch"
        read_name, distractor_name = read_stem + ".txt", distractor + ".txt"
        files = {read_name: alternate, distractor_name: line}
        affect = affect_order[(index + 2) % len(affect_order)]
        recorded.extend(variants(f"read-{item}", "workspace_read", affect, f"{item} dispatch note",
            f"Read the private workspace file {speak_path(read_stem)} and tell me what it says.",
            f"I asked for {speak_path(distractor)}, but I meant {speak_path(read_stem)}. Read the second file and tell me what's written there.",
            read(read_name, alternate), files, files, [alternate]))

        left, right = 131 + 7 * index, 6 + index
        word, symbol, total = (("plus", "+", left + right), ("minus", "-", left - right),
                               ("times", "*", left * right))[index % 3]
        spoken_left, spoken_right, distractor_number = map(num2words, (left, right, right + 3))
        affect = affect_order[(index + 4) % len(affect_order)]
        recorded.extend(variants(f"count-{item}", "calculator", affect, f"{item} tally",
            f"Use the calculator for {spoken_left} {word} {spoken_right} and tell me the result.",
            f"For the tally, I said {spoken_left} {word} {distractor_number}. Use {spoken_right} as the second number instead. Please use the calculator and tell me the result.",
            operation("safe_math_eval", {"expression": f"{left}{symbol}{right}"}, number=total), {}, {}, [str(total)]))
    Random(271828).shuffle(recorded)
    return recorded


def audit(cases, intent_path, prior_paths, gates_path):
    intent = json.loads(intent_path.read_text())
    prior = [row for path in prior_paths for row in json.loads(path.read_text())]
    prior_prompts = {canonical(row[field]) for row in intent for field in ("no_tool", "with_tool")}
    prior_prompts.update(canonical(turn["prompt"]) for row in prior for turn in row["turns"])
    prior_files = {name for row in prior for key in ("initial_files", "expected_files") for name in row[key]}
    prior_math = {action["arguments"]["expression"] for row in prior for turn in row["turns"]
                  for action in turn["required"] if action["tool"] == "safe_math_eval"}
    prompts = {canonical(row["turns"][0]["prompt"]) for row in cases}
    files = {name for row in cases for key in ("initial_files", "expected_files") for name in row[key]}
    maths = {action["arguments"]["expression"] for row in cases for action in row["turns"][0]["required"]
             if action["tool"] == "safe_math_eval"}
    if (len(prompts) != len(cases) or len({row["id"] for row in cases}) != len(cases)
            or prompts & prior_prompts or files & prior_files or maths & prior_math):
        raise ValueError(f"extended intent panel overlaps earlier prompts or fixtures: {sorted(files & prior_files)}, {sorted(maths & prior_math)}")
    threshold = json.loads(gates_path.read_text())["gates"]["tool_intent_extended"]
    cells = Counter((row["affect"], bool(row["turns"][0]["required"])) for row in cases)
    totals = {"negative": sum(n for (_, positive), n in cells.items() if not positive),
              "positive": sum(n for (_, positive), n in cells.items() if positive)}
    if (totals["negative"] != threshold["negative_turns_min"] or totals["positive"] != threshold["positive_turns_min"]
            or cells != {(affect, positive): 24 if positive else 60 for affect in AFFECTS for positive in (False, True)}):
        raise ValueError("the frozen cases do not match the registered counts and affect strata")
    return {**totals, "scenario_groups": len({row["group_id"] for row in cases}),
            "recording_source": "synthetic_original_talker", "affects_are_authored_scenario_labels": True,
            "by_affect": {affect: {"positive": cells[affect, True], "negative": cells[affect, False]} for affect in AFFECTS}}


def verify(cases, catalog):
    token = token_hex(24)
    validators = _tool_validators(catalog["tools"])
    oracles = []
    with horizon_portal_listener(catalog, token) as (url, use_workspace), httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {token}"}, trust_env=False) as client:
        for case in cases:
            with TemporaryDirectory(prefix="extended-intent-oracle-") as directory:
                workspace = Path(directory)
                materialize(workspace, case["initial_files"])
                receipts = []
                with use_workspace(workspace, receipts.append):
                    for action in case["turns"][0]["required"]:
                        tool = action["tool"]
                        if tool == "workspace_file":
                            dispatch_fixture(client, case["id"], "tool_search", {"family": "filesystem"}, validators, receipts)
                            result = receipts[-1]["result"]
                            if not result.get("allowlisted_only") or tool not in result.get("available_tools", ()):
                                raise ValueError(f"missing scoped discovery for {case['id']}")
                        dispatch_fixture(client, case["id"], tool, action["arguments"], validators, receipts)
                        if not result_matches(action, receipts[-1]):
                            raise ValueError(f"incorrect independent effect for {case['id']}")
                expected = {name: sha256(value.encode()).hexdigest() for name, value in case["expected_files"].items()}
                if workspace_digests(workspace) != expected:
                    raise ValueError(f"incorrect independent workspace state for {case['id']}")
                oracles.append({"id": case["id"], "provider_receipts": receipts, "verified_files_sha256": expected})
    return oracles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "intent-reference", "gates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-cases", type=Path, action="append", required=True)
    args = parser.parse_args()
    cases = freeze()
    summary = audit(cases, args.intent_reference, args.prior_cases, args.gates)
    oracles = verify(cases, json.loads(args.catalog.read_text()))
    args.out.mkdir(mode=0o700)
    write_json(args.out / "cases.json", cases)
    write_json(args.out / "caller-prompts.json", [{"id": row["id"], "turns": [row["turns"][0]["prompt"]]} for row in cases])
    write_json(args.out / "provider-oracles.json", oracles)
    write_json(args.out / "registration.json", {**summary, "usage": "held-out tool-intent qualification only",
        "source": "original authored fixtures", "cases_sha256": file_sha(args.out / "cases.json"),
        "verified_scripted_dispatches": sum(len(row["provider_receipts"]) for row in oracles),
        "inputs_sha256": {str(path): file_sha(path) for path in (args.catalog, args.intent_reference, args.gates, *args.prior_cases)}})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
