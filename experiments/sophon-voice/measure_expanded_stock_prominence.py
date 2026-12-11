"""Match new human emphasis targets to exact, independently aligned stock Talker audio."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from prepare_word_prominence import ROLES, locate_words, measure_audio, measure_pair
from register_local_prominence_pairs import word_clock


def run(args):
    links = read_pinned(args.links, args.links_sha256)
    targets = read_pinned(args.targets, links["targets_sha256"])
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    summary = read_pinned(args.stock / "summary.json", args.stock_summary_sha256)
    clock = read_pinned(args.recognition, args.recognition_sha256)
    inputs = read_pinned(args.inputs, clock["input_sha256"])
    audit = read_pinned(args.audit, source["audit_sha256"])
    captured = {row["id"]: row for row in summary["rows"]}
    recognized = {row["parent"]: row for row in clock["rows"]}
    if (source["arm"] != "stock" or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["panel_sha256"] != links["panel_sha256"] or source["decoder_steps"] != 2
            or source["sample_rate_hz"] != 24000
            or len(captured) != summary["planned"] or summary["planned"] != summary["replay_exact"]
            or len(recognized) != len(clock["rows"]) or set(captured) != set(recognized)
            or [(row["parent"], row["playback"]["sha256"]) for row in inputs["review"]]
            != [(row["id"], row["waveform_sha256"]) for row in summary["rows"]]
            or [{key: value for key, value in pair.items() if key != "native"} for pair in links["training_pairs"]] != targets["rows"]):
        raise ValueError("Stock captures, independent word clocks and matched human pairs must agree")

    planned, measurements, tasks, excluded = [], [], {}, []
    for pair in links["training_pairs"]:
        if pair["split"] != "train":
            raise ValueError("Expanded stock targets cannot draw from the protected speakers or scripts")
        focus = pair["target_indices"]
        context = pair["matched_context"]
        item = {"human_pair": pair["directed"], "human_target": pair["control_target"],
                "target_indices": focus, "word_clocks": {}}
        intervals, wavs = {}, {}
        for role in ROLES:
            ref = pair["native"][role]
            name = ref["id"]
            row, heard = captured[name], recognized[name]
            if (ref["capture"] != args.stock.name or row["waveform_sha256"] != heard["hash"]
                    or row["waveform_sha256"] != row["replay_sha256"] or not row["native_replay_exact"]
                    or (role == "directed") != ("<strong>" in row["tagged_text"])):
                raise ValueError(f"{name} is not the registered marked or neutral stock audio")
            interval, reason = word_clock(heard, context, focus[0], len(focus))
            if interval is None:
                excluded.append({"pair": pair["directed"], "role": role, "reason": reason})
                break
            spans, detected = locate_words(heard, context, len(focus), interval)
            if list(detected) != focus:
                raise ValueError(f"The independently located emphasis differs from the registered target in {name}")
            intervals[role] = interval
            wavs[role] = row
            item[role] = f"{args.stock.name}/{name}"
            item["word_clocks"][role] = [(span["start_s"], span["end_s"]) for span in spans]
        else:
            planned.append(pair | {"native_intervals": intervals})
            measurements.append(item)
            for role, row in wavs.items():
                name = item[role]
                task = tasks.setdefault(name, (name, args.stock / f"{row['id']}.wav",
                                               row["waveform_sha256"], row["replay_samples"], set()))
                task[-1].update(item["word_clocks"][role])
    if not planned:
        raise RuntimeError("No expanded matched stock pairs have independently located target and neighboring words")
    args.out.mkdir(mode=0o700)
    plan_path = args.out / "plan.json"
    write_json(plan_path, {"scope": "Expanded emphasis targets joined to exact original Talker captures",
                           "links_sha256": args.links_sha256, "by_fold": {"train": planned},
                           "sources": {args.stock.name: {"source_sha256": args.stock_source_sha256,
                                                        "summary_sha256": args.stock_summary_sha256,
                                                        "recognition_sha256": args.recognition_sha256}},
                           "excluded": excluded})
    observed = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, (name, spans) in enumerate(pool.map(measure_audio, tasks.values()), 1):
            observed[name] = spans
            print(f"progress {index}/{len(tasks)} stock word acoustics {name}", flush=True)
    for row in measurements:
        row["stock_acoustics"], row["stock_target"] = measure_pair(row, observed)
    write_json(args.out / "contrast.json", {"scope": "Training-only human and stock emphasis measurements",
                                          "plan_sha256": digest(plan_path), "targets_sha256": links["targets_sha256"],
                                          "measurement_code_sha256": digest(Path(measure_pair.__code__.co_filename)),
                                          "recordings": len(tasks), "rows": measurements})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("links", "targets", "stock", "recognition", "inputs", "audit", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("links-sha256", "stock-source-sha256", "stock-summary-sha256", "recognition-sha256"):
        cli.add_argument(f"--{name}", required=True)
    run(cli.parse_args())
