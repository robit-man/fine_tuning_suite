"""Verify the frozen quoted-role comparison and its lexical and typed screening gates."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from fit_prism_receipt_adapter import cue_locations
from prism_expression_fit_data import load_examples
from prism_receipt_tasks import make_cases
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import MARKUP, validate_speech_text


ARMS = ("frozen", "adapted")
REVIEW_LABEL = re.compile(r"(?:(?:it|this|that|the line)(?: is|'s) (?:a )?)?(question|statement)[.!]?(?:\s|$)")


def pin(path):
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": file_digest(stream, "sha256").hexdigest()}


def read(path):
    return json.loads(path.read_bytes())


def write(path, result):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def register(args):
    sources = {name: pin(getattr(args, name)) for name in ("profile", "base_renders", "base_screen", "pinned_tool_context")}
    examples = load_examples(args.base_renders, args.base_screen)["holdout"]
    acoustic = [{"id": row.name, "level": row.level, "style": row.style, "task": row.task,
                 "role_contrast": row.role_contrast, "expected": row.response, "input_sha256": row.input_sha256,
                 "verbatim": row.verbatim} for row in examples]
    if not any(row["role_contrast"] for row in acoustic):
        raise ValueError("The sealed holdout needs matched quoted-role scenes")
    typed = {row["id"]: row["kind"] for row in make_cases("holdout")}
    initial_tools = read(args.pinned_tool_context)["expression_tool_definitions"]
    result = {"scope": "Frozen native model screening before held-out Talker playback",
              "sources": sources, "holdout_audio": acoustic, "typed_holdout": typed,
              "evaluation_host_expert_layers": args.host_expert_layers,
              "initial_visible_tools": len(initial_tools), "fit_updates": args.updates}
    if placement_sources := getattr(args, "placement_sources", None):
        scenes = [row for row in read(placement_sources)["rows"] if row["split"] == "holdout"]
        eligible = {row["role_contrast"] for row in acoustic}
        registered = {row["scene"] for row in scenes}
        if (not eligible <= registered or len(registered) != len(scenes)
                or len({row["source_turn"]["conversation_id"] for row in scenes}) != len(scenes)):
            raise ValueError("The placement cohort must come from distinct reserved conversations")
        result.update(scope="Independent native quotation placement comparison",
                      placement_sources=pin(placement_sources), typed_holdout={},
                      placement_scenes=[{**{field: row[field] for field in ("scene", "position", "sentence_type")},
                                         "admitted": row["scene"] in eligible} for row in scenes])
    return result


def key(row):
    return row["id"], row["level"]


def unique(rows, key_for):
    indexed = {key_for(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate case in the comparison")
    return indexed


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_acoustic(registration, summary, journal):
    expected = unique(registration, key)
    actual = unique(summary["rows"], key)
    if actual != unique(journal, key) or actual.keys() != expected.keys() or summary["cases"] != len(expected):
        raise ValueError("Acoustic journal and report must contain every registered case exactly once")
    performed, reviewed, errors, exact_cues, unrequested = [], [], [], 0, []
    for item, identity in expected.items():
        row = actual[item]
        if any(row[field] != identity[field] for field in ("style", "task", "expected")):
            raise ValueError(f"Acoustic registration metadata changed for {item}")
        contrast = identity["role_contrast"]
        if row.get("role_contrast") != contrast or row.get("role") != (item[0].rsplit("-", 1)[1] if contrast else None):
            raise ValueError(f"Quoted-role identity changed for {item}")
        speakable = row["valid_cues"] is True
        if speakable and (row["error"] is not None or not row["answer"].strip() or row["unrequested_tools"]):
            raise ValueError(f"Speakable result conflicts with its generation record for {item}")
        if speakable:
            validate_speech_text(row["answer"])
        wer = word_error_rate(identity["verbatim"], MARKUP.sub("", row["answer"]).strip()) if speakable else 1.0
        if wer != row["wer"]:
            raise ValueError(f"Saved word score disagrees with the original evidence for {item}")
        placement = speakable and wer == 0 and cue_locations(identity["expected"]) == cue_locations(row["answer"])
        if row["exact_words_and_cue_positions"] is not placement:
            raise ValueError(f"Saved cue placement disagrees with the original evidence for {item}")
        if row.get("role") == "perform":
            performed.append({"id": row["id"], "level": row["level"], "verbatim": speakable and wer == 0})
        elif row.get("role") == "review":
            reviewed.append({"id": row["id"], "level": row["level"], "speakable": speakable})
        exact_cues += int(row["task"] == "fixed_reading" and placement)
        if row["error"] is not None:
            errors.append(item)
        if row["unrequested_tools"]:
            unrequested.append(item)
    role = summary["role_contrast"]
    exact = sum(row["verbatim"] for row in performed)
    if (role["perform_cases"] != len(performed) or role["verbatim_performances"] != exact
            or role["review_cases"] != len(reviewed)
            or role["speakable_replies_to_review_requests"] != sum(row["speakable"] for row in reviewed)
            or summary["exact_words_and_cue_positions"] != exact_cues):
        raise ValueError("Acoustic aggregates disagree with the individual attempt records")
    return {"cases": len(actual), "verbatim_performances": exact, "perform_cases": len(performed),
            "speakable_reviews": sum(row["speakable"] for row in reviewed), "review_cases": len(reviewed),
            "fixed_exact_words_and_cue_positions": exact_cues, "generation_errors": errors,
            "unrequested_tool_cases": unrequested, "performances": performed, "reviews": reviewed}


def verify_typed(expected, summary, log):
    rows = unique(read_jsonl(log), lambda row: row["id"])
    if (summary["log_sha256"] != pin(log)["sha256"] or rows.keys() != expected.keys()
            or summary["cases"] != len(expected)):
        raise ValueError("Typed journal differs from the sealed holdout or summary")
    passed = set()
    for name, row in rows.items():
        decision = row["error"] is None and all(row[field] is True for field in ("exact_rounds", "linked", "grounded"))
        if row["kind"] != expected[name] or row["passed"] is not decision:
            raise ValueError(f"Invalid typed result for {name}")
        if decision:
            passed.add(name)
    if (summary["passed"] != len(passed) or summary["exact_rounds"] != sum(row["exact_rounds"] for row in rows.values())
            or summary["by_kind"] != dict(Counter(rows[name]["kind"] for name in passed))):
        raise ValueError("Typed aggregates disagree with the individual attempt records")
    return passed


def compare_placements(scenes, attempts):
    by_scene = unique(scenes, lambda row: row["scene"])
    counts = {}
    for scene in scenes:
        counts.setdefault(scene["position"], Counter()).update(
            registered_scenes=1, admitted_scenes=int(scene["admitted"]))
    result = {}
    for arm, rows in attempts.items():
        coverage = {position: dict(values, attempts=0, performances=0, verbatim_performances=0,
                                   reviews=0, speakable_reviews=0, correct_review_labels=0,
                                   incorrect_review_labels=0, unclassified_reviews=0)
                    for position, values in counts.items()}
        for row in rows:
            scene = by_scene[row["role_contrast"]]
            if not scene["admitted"]:
                raise ValueError(f"Unexpected evaluation of an unadmitted scene: {scene['scene']}")
            position = coverage[scene["position"]]
            position["attempts"] += 1
            if row["role"] == "perform":
                position["performances"] += 1
                position["verbatim_performances"] += int(row["valid_cues"] and row["wer"] == 0)
            elif row["role"] == "review":
                position["reviews"] += 1
                if row["valid_cues"]:
                    position["speakable_reviews"] += 1
                    text = MARKUP.sub("", row["answer"]).strip().casefold()
                    label = REVIEW_LABEL.fullmatch(text.split(".", 1)[0].strip())
                    if label:
                        key = "correct_review_labels" if scene["sentence_type"] == label[1] else "incorrect_review_labels"
                    else:
                        key = "unclassified_reviews"
                    position[key] += 1
        result[arm] = coverage
    return result


def review(args):
    reg = read(args.registration)
    if pin(args.registration)["sha256"] != args.registration_sha256:
        raise ValueError("The comparison registration digest changed")
    profile_pin = reg["sources"]["profile"]
    profile_path = Path(profile_pin["path"])
    profile = read(profile_path)
    if pin(profile_path) != profile_pin:
        raise ValueError("The fitted profile digest changed")
    selection = read(args.checkpoint)
    adapter = pin(args.checkpoint.with_name("attention.safetensors"))["sha256"]
    if (selection["completed_fit"]["updates"] != reg["fit_updates"]
            or selection["parent_profile_sha256"] != profile_pin["sha256"]
            or selection["completed_fit"]["adapter_sha256"] != adapter or selection["adapter_sha256"] != adapter):
        raise ValueError("The checkpoint must be sealed from the scheduled fit")
    parent = profile["qwen4"]["adapter"]["sha256"]
    profile["qwen4"]["host_expert_layers"] = reg["evaluation_host_expert_layers"]
    if read(args.evaluation_profile) != profile:
        raise ValueError("The evaluation profile differs from the registered settings")
    expected = {name: source["sha256"] for name, source in reg["sources"].items()}
    expected.update(profile=pin(args.evaluation_profile)["sha256"], parent_adapter=parent, adapter=adapter)
    result = read(args.report)
    conditions = result["conditions"]
    if (conditions["sha256"] != expected or conditions["reference"] != "profile_adapter"
            or conditions["initial_visible_tools"] != reg["initial_visible_tools"]
            or conditions["expression_attempts"] != len(ARMS) * len(reg["holdout_audio"])
            or result["inputs"] != expected):
        raise ValueError("The comparison did not use the registered inputs, tools and checkpoint")
    audio_log = args.report.with_name("expression-attempts.jsonl")
    attempts = {arm: [] for arm in ARMS}
    for row in read_jsonl(audio_log):
        arm, lane = row.pop("arm"), row.pop("lane")
        if lane != "audio" or arm not in attempts:
            raise ValueError("Unexpected comparison arm or input lane")
        attempts[arm].append(row)
    acoustic, typed, pins = {}, {}, {}
    for arm in ARMS:
        acoustic[arm] = verify_acoustic(reg["holdout_audio"], result[arm], attempts[arm])
        if "placement_scenes" in reg:
            continue
        log = args.report.with_name(f"typed-{arm}.jsonl")
        typed[arm] = verify_typed(reg["typed_holdout"], result["typed_holdout"][arm], log)
        pins[arm] = pin(log)["sha256"]
    if "placement_scenes" in reg:
        if pin(Path(reg["placement_sources"]["path"])) != reg["placement_sources"] or result["typed_holdout"]:
            raise ValueError("The placement source changed or unexpected typed attempts were recorded")
        return {"scope": reg["scope"], "registration_sha256": args.registration_sha256,
                "adapter_sha256": adapter, "checkpoint_sha256": pin(args.checkpoint)["sha256"],
                "selected_update": selection["update"], "report_sha256": pin(args.report)["sha256"],
                "audio_log_sha256": pin(audio_log)["sha256"], "acoustic": acoustic,
                "by_placement": compare_placements(reg["placement_scenes"], attempts)}
    candidate, baseline = acoustic["adapted"], acoustic["frozen"]
    gates = {"verbatim_quoted_performance": candidate["verbatim_performances"] == candidate["perform_cases"],
             "typed_retention": len(typed["adapted"]) >= len(typed["frozen"]),
             "word_and_cue_retention": candidate["fixed_exact_words_and_cue_positions"] >= baseline["fixed_exact_words_and_cue_positions"]}
    return {"scope": reg["scope"], "registration_sha256": args.registration_sha256,
            "adapter_sha256": adapter, "checkpoint_sha256": pin(args.checkpoint)["sha256"],
            "selected_update": selection["update"], "report_sha256": pin(args.report)["sha256"],
            "audio_log_sha256": pin(audio_log)["sha256"], "typed_log_sha256": pins,
            "acoustic": acoustic, "typed_cases": len(reg["typed_holdout"]),
            "typed_passed": {arm: len(passed) for arm, passed in typed.items()},
            "typed_gains": sorted(typed["adapted"] - typed["frozen"]),
            "typed_misses": sorted(typed["frozen"] - typed["adapted"]),
            "screen": "gateway_replay" if all(gates.values()) else "miss", "gates": gates}


def paired_input_stats(audio, transcript):
    spoken, typed = unique(audio, key), unique(transcript, key)
    if spoken.keys() != typed.keys():
        raise ValueError("Audio and transcript controls require the same role and strength cases")
    counts = {"both": 0, "audio_only": 0, "transcript_only": 0, "neither": 0}
    pairs = []
    for case, first in spoken.items():
        second = typed[case]
        if any(first[field] != second[field] for field in ("role", "expected", "task", "style")):
            raise ValueError(f"The diagnostic changed the registered case {case}")
        if first["role"] == "perform":
            audio_pass, text_pass = (item["valid_cues"] and item["wer"] == 0 for item in (first, second))
            label = {(True, True): "both", (True, False): "audio_only", (False, True): "transcript_only",
                     (False, False): "neither"}[audio_pass, text_pass]
            counts[label] += 1
        pairs.append({"id": case[0], "level": case[1], "role": first["role"],
                      **{name: {field: item[field] for field in ("answer", "wer", "valid_cues", "error", "unrequested_tools")}
                         for name, item in (("audio", first), ("transcript", second))}})
    return {"perform_pairs": sum(counts.values()), "exact_by_lane": counts, "cases": pairs}


def compare_inputs(args):
    registration = read(args.registration)
    decision = read(args.audio_decision)
    audio_log = args.audio_report.with_name("expression-attempts.jsonl")
    pins = {name: pin(path)["sha256"] for name, path in (("registration", args.registration),
           ("report", args.audio_report), ("audio_log", audio_log))}
    if pins != {name: decision[f"{name}_sha256"] for name in pins}:
        raise ValueError("Use the sealed original audio decision and its complete receipt set")
    audio = read(args.audio_report)
    text = read(args.transcript_report)
    roles = [row for row in registration["holdout_audio"] if row["role_contrast"]]
    conditions = text["conditions"]
    if (not roles or conditions.get("cohort") != "role_contrasts" or text["frozen"] is not None or text["adapted"] is not None
            or conditions["expression_attempts"] != len(ARMS) * len(roles)
            or conditions["sha256"] != audio["conditions"]["sha256"] or text["inputs"] != audio["inputs"]
            or conditions["initial_visible_tools"] != audio["conditions"]["initial_visible_tools"]
            or conditions["reference"] != audio["conditions"]["reference"]):
        raise ValueError("The exact-text control differs from the frozen audio profile, tools or cohort")
    runtime_fields = ("native_decoding", "native_host_expert_layers", "native_attention_adapter_sha256",
                      "native_attention_adapter_targets", "native_reasoning_effort")
    ready = {lane: path.with_name("ready.json") for lane, path in (("audio", args.audio_report),
                                                                 ("transcript", args.transcript_report))}
    runtime = {lane: read(path)["runtime"] for lane, path in ready.items()}
    if any(runtime["audio"][field] != runtime["transcript"][field] for field in runtime_fields):
        raise ValueError("Native runtime initialization differs between audio and exact text")

    def journal(path, lane):
        arms = {arm: [] for arm in ARMS}
        for row in read_jsonl(path):
            arm = row.pop("arm")
            if row.pop("lane") != lane or arm not in arms:
                raise ValueError("The paired input journal must contain only the declared arm and lane")
            arms[arm].append(row)
        return arms

    transcript_log = args.transcript_report.with_name("expression-attempts.jsonl")
    journals = {"audio": journal(audio_log, "audio"), "transcript": journal(transcript_log, "transcript")}
    arms = {}
    for arm in ARMS:
        verify_acoustic(registration["holdout_audio"], audio[arm], journals["audio"][arm])
        transcript = text["exact_transcript_control"][arm]
        verify_acoustic(roles, transcript, journals["transcript"][arm])
        arms[arm] = paired_input_stats([row for row in audio[arm]["rows"] if row.get("role_contrast")], transcript["rows"])
    return {"scope": "Diagnostic comparison of audio and exact caller text before speech synthesis",
            "audio_sha256": pins, "audio_decision_sha256": pin(args.audio_decision)["sha256"],
            "runtime_receipt_sha256": {lane: pin(path)["sha256"] for lane, path in ready.items()},
            "transcript_report_sha256": pin(args.transcript_report)["sha256"],
            "transcript_log_sha256": pin(transcript_log)["sha256"], "arms": arms}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("register")
    qualify = commands.add_parser("review")
    inputs = commands.add_parser("compare-inputs")
    for command, paths in ((freeze, ("profile", "base-renders", "base-screen", "pinned-tool-context")),
                           (qualify, ("registration", "checkpoint", "evaluation-profile", "report")),
                           (inputs, ("registration", "audio-report", "audio-decision", "transcript-report"))):
        for name in (*paths, "out"):
            command.add_argument(f"--{name}", required=True, type=Path)
    freeze.add_argument("--host-expert-layers", required=True, type=int)
    freeze.add_argument("--updates", required=True, type=int)
    freeze.add_argument("--placement-sources", type=Path, help="Register a separate acoustic comparison on reserved conversation placements")
    qualify.add_argument("--registration-sha256", required=True)
    args = parser.parse_args()
    result = {"register": register, "review": review, "compare-inputs": compare_inputs}[args.command](args)
    write(args.out, result)


if __name__ == "__main__":
    main()
