"""Isolate native acoustic components on a completed graded development panel."""

from argparse import ArgumentParser
from pathlib import Path
import wave

from audit_opening_breath import digest, read_pinned, write_json
from classify_grade_training_replay import CLOCK_FIELDS
from compare_native_expression import read_clocks, word_catalog


COHORTS = ("original", "additional")
ARMS = ("stock", "directed", "stock_codes", "stock_residual")


def inventory(root, cohort, pins):
    directory = root / cohort
    score = read_pinned(directory / "held-verdict.json", pins["score_sha256"])
    source = read_pinned(directory / "held/source.json", pins["source_sha256"])
    plan = read_pinned(directory / "registration.json", score["registration_sha256"])
    capture = read_pinned(directory / "held/summary.json", score["capture_sha256"])
    cases = {row["id"]: row for row in plan["rows"] if row["split"] == "dev"}
    takes = {row["id"]: row for row in capture["rows"]}
    expected = {f"{name}-{arm}" for name in cases for arm in ("stock", "zero", "light", "strong")}
    if (source["graded_split"] != "dev" or score["split"] != "dev"
            or source["script_registration_sha256"] != score["registration_sha256"]
            or len(takes) != len(capture["rows"]) or takes.keys() != expected
            or not len(takes) == capture["completed"] == capture["planned"] == capture["replay_exact"]):
        raise ValueError("Require the complete independently scored development capture")
    for name, case in cases.items():
        for arm in ("stock", "zero", "light", "strong"):
            row = takes[f"{name}-{arm}"]
            if (case["text"] != row["tagged_text"] or not row["native_replay_exact"]
                    or row["waveform_sha256"] != row["replay_sha256"]):
                raise ValueError("An original Talker capture failed exact replay")
        if takes[f"{name}-zero"]["waveform_sha256"] != takes[f"{name}-stock"]["waveform_sha256"]:
            raise ValueError("The component audit requires an exact zero control")
    return directory, cases, takes, source


def freeze(args):
    decision = read_pinned(args.root / "development-decision.json", args.decision_sha256)
    pins = {cohort: {
        "score_sha256": digest(args.root / cohort / "held-verdict.json"),
        "source_sha256": digest(args.root / cohort / "held/source.json"),
    } for cohort in COHORTS}
    matched, unmatched = [], []
    for cohort in COHORTS:
        _, cases, takes, _ = inventory(args.root, cohort, pins[cohort])
        for name, case in cases.items():
            stock = takes[f"{name}-stock"]
            for grade in ("light", "strong"):
                directed = takes[f"{name}-{grade}"]
                different = [field for field in CLOCK_FIELDS if stock[field] != directed[field]]
                row = {"cohort": cohort, "case": name, "grade": grade, "style": case["style"],
                       "stock": stock["id"], "directed": directed["id"]}
                if different:
                    unmatched.append({**row, "changed_schedule": different})
                else:
                    matched.append(row)
    if not matched or len(matched) + len(unmatched) != decision["registered_steps"]:
        raise ValueError("The audit must account for every registered grade")
    write_json(args.out, {"scope": "Held diagnostic only. No training targets.",
                          "root": str(args.root.resolve()), "decision_sha256": args.decision_sha256,
                          "inputs": pins, "matched": matched, "unmatched": unmatched})


def replay(args):
    import torch

    from capture_native_word_mels import load_audited_engine
    from probe_graded_codec_residual import components, original, render
    from training_suite.training.sophon_voice.latent_targets import _wav

    plan = read_pinned(args.plan, args.plan_sha256)
    root = Path(plan["root"])
    read_pinned(root / "development-decision.json", plan["decision_sha256"])
    sources = {cohort: inventory(root, cohort, pins) for cohort, pins in plan["inputs"].items()}
    identity = sources["original"][-1]
    if any(source[-1][key] != identity[key] for source in sources.values()
           for key in ("audit_sha256", "voice_sha256", "upstream_commit", "weight_storage", "grading_fit_sha256")):
        raise ValueError("The audited cohorts must share the same speech model and voice")
    engine, core = load_audited_engine(args, identity)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("Expected the original independent hard code and residual paths")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "pairs": len(plan["matched"])})
    rows = []
    with torch.inference_mode():
        for index, pair in enumerate(plan["matched"], 1):
            directory, cases, takes, _ = sources[pair["cohort"]]
            stock, directed = (takes[pair[arm]] for arm in ARMS[:2])
            if any(stock[field] != directed[field] for field in CLOCK_FIELDS):
                raise ValueError("A crossed pair lost its original schedule match")
            a, a_pcm = original(directory / "held", stock)
            b, b_pcm = original(directory / "held", directed)
            schedule = directed["native_adapter_plans"]
            base, changed = components(core.m2, a, schedule), components(core.m2, b, schedule)
            existing = {"stock": a_pcm, "directed": b_pcm}
            payloads = {}
            for arm, (codes, residual) in zip(ARMS, ((base, base), (changed, changed),
                                                    (base, changed), (changed, base)), strict=True):
                conditioning = [(code[1] + tail[2]).transpose(1, 2)
                                for code, tail in zip(codes, residual, strict=True)]
                pcm = render(engine, core, directed, b, conditioning)
                if arm in existing:
                    if pcm != existing[arm]:
                        raise ValueError(f"Unchanged {arm} did not reproduce {pair['directed']}")
                    continue
                filename = f"pair-{index:02d}-{arm}.wav"
                _wav(args.out / filename, pcm)
                payloads[arm] = {"file": filename, "sha256": digest(args.out / filename)}
            changed_codes, total_codes = 0, 0
            for window, left, right in zip(schedule, base, changed, strict=True):
                start, _, first, stop = window
                slots = slice(4 * (first - start), 4 * (stop - start))
                keep = engine.keep65(4 * first, 4 * (stop - first))[::2]
                emitted = left[0][0, slots][keep]
                changed_codes += int((emitted != right[0][0, slots][keep]).sum())
                total_codes += emitted.numel()
            rows.append({**pair, "text": cases[pair["case"]]["text"], "hybrids": payloads,
                         "changed_codes": changed_codes, "total_codes": total_codes})
            print(f"pair {index}/{len(plan['matched'])} {pair['directed']} exact controls", flush=True)
    write_json(args.out / "summary.json", {"plan_sha256": args.plan_sha256, "rows": rows})


def catalog(args):
    folder = args.replay.parent
    replayed = read_pinned(args.replay, args.replay_sha256)
    plan = read_pinned(args.plan, replayed["plan_sha256"])
    root = Path(plan["root"])
    originals = {}
    for cohort, pins in plan["inputs"].items():
        _, _, takes, _ = inventory(root, cohort, pins)
        for key, row in takes.items():
            originals.setdefault((row["tagged_text"], row["waveform_sha256"]), (cohort, key))
    args.out.mkdir(mode=0o700)
    ctc, whisper, aliases, seen = [], [], {}, {}
    for row in replayed["rows"]:
        for arm, payload in row["hybrids"].items():
            wav = folder / payload["file"]
            key = (row["text"], payload["sha256"])
            if digest(wav) != key[1]:
                raise ValueError("A crossed waveform changed before recognition")
            if key in originals:
                aliases[wav.name] = originals[key]
                continue
            if key not in seen:
                seen[key] = wav.stem
                with wave.open(str(wav), "rb") as audio:
                    if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
                        raise ValueError("Use the original 24 kHz PCM16 waveform")
                    samples = audio.getnframes()
                (args.out / wav.name).hardlink_to(wav)
                ctc.append({"parent": wav.stem, "speaker": "default-clone", "annotation": row["text"],
                            "review_stratum": arm, "playback": {"file": wav.name, "sha256": key[1]}})
                whisper.append({"id": wav.stem, "file": wav.name, "text": row["text"], "language": "en",
                                "samples": samples, "waveform_sha256": key[1], "max_arrival_gap_ms": None})
            aliases[wav.name] = ("hybrid", seen[key])
    write_json(args.out / "ctc-input.json", {"review": ctc})
    write_json(args.out / "whisper-input.json", {"cases": whisper})
    write_json(args.out / "aliases.json", {"replay_sha256": args.replay_sha256, "rows": aliases,
                                          "unique_hybrids": len(whisper)})


def score(args):
    import numpy as np

    from admit_whisper_word_pairs import supported_words
    from audit_voiced_grain import inventory as waveform_inventory
    from score_graded_native_delivery import provider_targets
    from score_graded_stock_factorial import compare_case
    from training_suite.evals.transcription import word_error_counts

    replayed = read_pinned(args.replay, args.replay_sha256)
    plan = read_pinned(args.plan, replayed["plan_sha256"])
    aliases = read_pinned(args.clocks / "aliases.json", args.aliases_sha256)
    policy = read_pinned(args.policy, args.policy_sha256)["policy"]
    if aliases["replay_sha256"] != args.replay_sha256 or len(replayed["rows"]) != len(plan["matched"]):
        raise ValueError("Expected complete, replay-bound aliases and paired controls")
    scales = np.asarray(policy["axis_scales"])
    root = Path(plan["root"])
    sources = {cohort: inventory(root, cohort, pins) for cohort, pins in plan["inputs"].items()}
    clocks = {cohort: read_clocks(directory / "held-clock", word_catalog(directory / "held-clock"))
              for cohort, (directory, _, _, _) in sources.items()}
    clocks["hybrid"] = (read_clocks(args.clocks, word_catalog(args.clocks)) if aliases["unique_hybrids"] else ({}, {}))
    rows, cached = [], {}
    for row in replayed["rows"]:
        directory, cases, takes, _ = sources[row["cohort"]]
        edits, timed, audio = {}, {}, {}
        for arm in ARMS:
            if arm in row["hybrids"]:
                payload = row["hybrids"][arm]
                path = args.replay.parent / payload["file"]
                checksum = payload["sha256"]
                cohort, key = aliases["rows"][path.name]
            else:
                cohort, key = row["cohort"], row[arm]
                path = directory / "held" / f"{key}.wav"
                checksum = takes[key]["waveform_sha256"]
            ctc, whisper = (clock[key] for clock in clocks[cohort])
            if not checksum == ctc["hash"] == whisper["input_sha256"] == digest(path):
                raise ValueError("The word clocks and acoustic controls must use the same original PCM")
            if checksum not in cached:
                cached[checksum] = waveform_inventory(path, checksum)
            audio[arm] = cached[checksum]
            timed[arm] = supported_words(row["text"], ctc, whisper)
            edits[arm] = [word_error_counts(row["text"], text)[0] for text in (ctc["decoded"], whisper["transcript"])]
        grade = ("light", "strong").index(row["grade"])
        target = {key: matrix[:, grade] for key, matrix in provider_targets(cases[row["case"]]).items()}
        rows.append({**row, "edits": edits, **compare_case(target, timed, audio, scales)})
    write_json(args.out, {"scope": "Held decoder attribution only. The primary development gates are unchanged.",
                         "replay_sha256": args.replay_sha256, "matched_grades": len(rows),
                         "unmatched_grades": len(plan["unmatched"]), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    specifications = (
        (freeze, ("root", "out"), ("decision-sha256",)),
        (replay, ("plan", "audit", "model", "upstream", "out"), ("plan-sha256", "gpu")),
        (catalog, ("plan", "replay", "out"), ("replay-sha256",)),
        (score, ("plan", "replay", "clocks", "policy", "out"), ("replay-sha256", "aliases-sha256", "policy-sha256")),
    )
    for command, paths, values in specifications:
        cli = modes.add_parser(command.__name__)
        for name in paths:
            cli.add_argument(f"--{name}", type=Path, required=True)
        for name in values:
            cli.add_argument(f"--{name}", required=True)
        if command is replay:
            cli.add_argument("--memory-mib", type=int, required=True)
        cli.set_defaults(run=command)
    args = parser.parse_args()
    args.run(args)
