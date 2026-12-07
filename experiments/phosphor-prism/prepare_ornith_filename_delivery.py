"""Freeze paired filename readings and quoted speech for a read-only Ornith replay."""

import argparse
import json
from pathlib import Path

from prepare_expression_qualification import normalized, prior_prompts
from prepare_tool_horizon import read, spoken_file, turn
from tool_horizon_recording import file_sha, write_json


SCENARIOS = (
    ("workboard", "map-dawn", "mat-dawn", "pencil drawer", "paper drawer"),
    ("loading-dock", "dock-veil", "dog-veil", "silver handle", "copper handle"),
    ("catalog", "reed-peak", "reed-pick", "quiet bell", "small bell"),
    ("paint-rack", "paint-fold", "pane-fold", "plum cushion", "linen cushion"),
    ("shift-log", "mist-bay", "miss-bay", "upper shelf", "lower shelf"),
    ("repair-desk", "seat-glow", "seed-glow", "still river", "wide river"),
)


def cases():
    for group, target, neighbor, content, decoy in SCENARIOS:
        first, second = target.split("-")
        filename = f"{target}.txt"
        files = {filename: content, f"{neighbor}.txt": decoy}
        readings = {
            "punctuation": spoken_file(filename),
            "word_parts": f"the text file named {first} and {second} with a hyphen between the words",
            "spelled": f"the text file spelled {', '.join(first.upper())}, hyphen, {', '.join(second.upper())}",
        }
        for variant, name in readings.items():
            yield ({"id": f"filename-{group}-{variant}", "template_cluster": group, "horizon": "short",
                    "initial_files": files, "expected_files": files,
                    "turns": [turn(f"Please read {name} from the workspace and tell me the phrase inside.",
                                   read(filename, content), spoken=[content])]},
                   {"variant": variant, "path": filename, "neighbor": f"{neighbor}.txt", "action": "read"})
        prompt = (f"I'm practicing a line for a read-through. A character says, please read {readings['punctuation']} "
                  "from the workspace and tell me the phrase inside. Does that line sound clear?")
        yield ({"id": f"filename-{group}-quoted", "template_cluster": group, "horizon": "short",
                "initial_files": files, "expected_files": files, "turns": [turn(prompt)]},
               {"variant": "quoted", "path": filename, "neighbor": f"{neighbor}.txt", "action": "none"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    documents = [path.read_text() for path in args.protected]
    protected_prompts = {normalized(prompt) for document in documents for prompt in prior_prompts(json.loads(document))}
    registered, prompts, used = {}, [], set()
    for case, control in cases():
        prompt = case["turns"][0]["prompt"]
        words = normalized(prompt)
        if words in used or words in protected_prompts:
            raise ValueError(f"caller request overlaps registered audio: {case['id']}")
        if any(path in document for path in case["initial_files"] for document in documents):
            raise ValueError(f"filename overlaps a protected panel: {case['id']}")
        used.add(words)
        registered[case["id"]] = control
        prompts.append(case)

    # Interleave groups and rotate the four readings to distribute replay order.
    schedule = [prompts[4 * group + (position + group) % 4]
                for position in range(4) for group in range(len(SCENARIOS))]
    args.out.mkdir(mode=0o700)
    write_json(args.out / "cases.json", schedule)
    write_json(args.out / "caller-prompts.json", [{"id": case["id"], "turns": [case["turns"][0]["prompt"]]}
                                                 for case in schedule])
    write_json(args.out / "registration.json", {
        "scope": "Held-out development. Same read-only workspace and target across filename readings.",
        "scenario_groups": len(SCENARIOS), "caller_turns": len(schedule),
        "protected_prompts": len(protected_prompts), "cases": registered,
        "protected_sha256": {str(path.resolve()): file_sha(path) for path in args.protected},
    })


if __name__ == "__main__":
    main()
