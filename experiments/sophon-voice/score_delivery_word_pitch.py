"""Register and score relative word pitch on the frozen six-style development panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import MATERIAL_SEMITONES, MIN_POSTERIOR, word_pitch
from prepare_talker_word_alignment import anchors_on_reference
from prepare_word_prominence import measure_audio
from score_native_delivery import capture_rows


def measure(recordings, spans):
    tasks = [(name, *recordings[name], sorted(windows)) for name, windows in spans.items()]
    observed = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for index, (name, values) in enumerate(pool.map(measure_audio, tasks, chunksize=2), 1):
            observed[name] = values
            print(f"progress {index}/{len(tasks)} measured {name}", flush=True)
    return observed


def spans_for(anchors, index, seconds):
    spans = []
    for position in (index - 1, index, index + 1):
        word = anchors.get(position)
        if word is None or word["posterior_mean"] < MIN_POSTERIOR:
            return None
        start, end = word["start_s"], word["end_s"]
        if not 0 <= start < end <= seconds:
            return None
        spans.append((start, end))
    return spans


def register(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    human = read_pinned(args.human_manifest, args.human_manifest_sha256)
    clock = read_pinned(args.human_clock, args.human_clock_sha256)
    if clock["input_sha256"] != args.human_manifest_sha256 or human["source_sha256"] != plan["source_manifest_sha256"]:
        raise ValueError("the independent human clock must match the registered source corpus")
    items = {row["parent"]: row for row in human["review"]}
    clocks = {row["parent"]: row for row in clock["rows"]}
    used = {link[role] for style in plan["by_style"].values()
            for link in style["links"].values() for role in ("neutral", "directed")}
    if set(items) != used or set(clocks) != used or len(clocks) != len(clock["rows"]):
        raise ValueError("human word alignment must account for all registered takes")
    recordings, intervals = {}, defaultdict(set)
    candidates, exclusions = [], Counter()
    for style, group in plan["by_style"].items():
        panel = read_pinned(args.registration.parent / group["panel"], group["sha256"])
        for name, _, text in panel:
            link = group["links"][name]
            lexical = words(text)
            context = {role: link[role] for role in ("neutral", "directed")}
            for source in context.values():
                row, timing = items[source], clocks[source]
                if (row["speaker"] != link["actor"] or words(row["annotation"]) != lexical
                        or row["playback"]["sha256"] != timing["hash"]):
                    raise ValueError(f"unmatched human reading in {name}")
                recordings[source] = (args.human_manifest.parent / row["playback"]["file"],
                                      timing["hash"], round(timing["seconds"] * 24000))
            anchors = {source: anchors_on_reference(lexical, clocks[source]) for source in context.values()}
            for index in range(1, len(lexical) - 1):
                windows = {role: spans_for(anchors[source], index, clocks[source]["seconds"])
                           for role, source in context.items()}
                if not all(windows.values()):
                    exclusions["unaligned_human"] += 1
                    continue
                for role, source in context.items():
                    intervals[source].update(windows[role])
                candidates.append({"case": name, "style": style, "script_sha256": link["text_sha256"],
                                   "word_index": index, "words": lexical[index-1:index+2],
                                   "recordings": context, "human_clocks": windows})
    observed = measure(recordings, intervals)
    rows = []
    for candidate in candidates:
        pitch = {role: word_pitch([observed[source][window] for window in candidate["human_clocks"][role]])
                 for role, source in candidate["recordings"].items()}
        if any(value is None for value in pitch.values()):
            exclusions["unvoiced_human"] += 1
            continue
        rows.append({**candidate, "pitch": pitch})
    write_json(args.out, {"scope": "Human-only registration for independent relative word pitch",
                          "registration_sha256": args.registration_sha256, "source_sha256": digest(Path(__file__)),
                          "human_manifest_sha256": args.human_manifest_sha256,
                          "human_clock_sha256": args.human_clock_sha256, "human_exclusions": exclusions,
                          "aligned_human": len(candidates), "rows": rows})


def score(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    contexts = read_pinned(args.pitch_panel, args.pitch_panel_sha256)
    if contexts["registration_sha256"] != args.registration_sha256:
        raise ValueError("word-pitch panel differs from the registered development waveforms")
    recordings, spans, words_by_key = {}, defaultdict(set), {}
    for phase, path, pin in (("stock", args.stock_score, args.stock_score_sha256),
                             ("candidate", args.candidate_score, args.candidate_score_sha256)):
        observed = read_pinned(path, pin)
        renders, settings, capture_pins = capture_rows(args.registration.parent, plan, phase, args.voice_sha256,
                                                      observed["fit_sha256"], observed["condition_sha256"])
        if (observed["phase"] != phase or observed["registration_sha256"] != args.registration_sha256
                or observed["native_settings"] != settings or observed["captures"] != capture_pins
                or len(observed["rows"]) != len(renders)):
            raise ValueError("word timestamps must describe the registered native captures")
        arm = "stock" if phase == "stock" else "100"
        for row in observed["rows"]:
            if row["arm"] != arm:
                continue
            key = (row["style"], row["case"], arm)
            source = renders[key]
            if key in words_by_key or source["waveform_sha256"] != row["waveform_sha256"]:
                raise ValueError("ambiguous or mismatched waveform score")
            lexical = words(row["reference"])
            timestamps = [dict(span, word=token, posterior_mean=1.)
                          for span in row["words"] for token in words(span["word"])]
            words_by_key[key] = lexical, anchors_on_reference(lexical, {"word_spans": timestamps})
            recordings[key] = source["path"], source["waveform_sha256"], source["replay_samples"]
    examples, exclusions = [], Counter()
    for context in contexts["rows"]:
        index = context["word_index"]
        windows = {}
        for arm in ("stock", "100"):
            key = context["style"], context["case"], arm
            lexical, anchors = words_by_key[key]
            if lexical[index-1:index+2] != context["words"]:
                raise ValueError("registered pitch context has different words")
            window = spans_for(anchors, index, recordings[key][2] / 24000)
            if window:
                windows[key] = window
        if len(windows) < 2:
            exclusions["unaligned_generated"] += 1
            continue
        for key, window in windows.items():
            spans[key].update(window)
        examples.append((context, windows))
    acoustic = measure(recordings, spans)
    results, totals = [], defaultdict(Counter)
    for item, windows in examples:
        pitch = [word_pitch([acoustic[key][span] for span in window]) for key, window in windows.items()]
        if any(value is None for value in pitch):
            exclusions["unvoiced_generated"] += 1
            continue
        initial, candidate = (value["relative_semitones"] for value in pitch)
        human = item["pitch"]["directed"]["relative_semitones"]
        change = human - initial
        moved = candidate - initial
        delta = abs(candidate - human) - abs(initial - human)
        category = "fall" if change <= -MATERIAL_SEMITONES else "rise" if change >= MATERIAL_SEMITONES else "flat"
        totals[category]["measured"] += 1
        totals[category]["correct_direction"] += int(moved * change > 0 and abs(moved) >= .1)
        totals[category]["closer"] += int(delta < -1e-8)
        results.append({"case": item["case"], "style": item["style"], "script_sha256": item["script_sha256"],
                        "word_index": item["word_index"], "stock_st": initial, "candidate_st": candidate,
                        "human_st": human, "absolute_error_delta_st": delta})
    write_json(args.out, {"scope": "Original Talker free generation. Relative word pitch under six whole-delivery conditions.",
                          "pitch_panel_sha256": args.pitch_panel_sha256, "stock_score_sha256": args.stock_score_sha256,
                          "candidate_score_sha256": args.candidate_score_sha256, "registered_contexts": len(contexts["rows"]),
                          "comparable_contexts": len(results), "generated_exclusions": exclusions,
                          "median_paired_error_delta_st": median(row["absolute_error_delta_st"] for row in results)
                          if results else None, "signs": dict(totals), "rows": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    registration = commands.add_parser("register")
    comparison = commands.add_parser("score")
    for command in (registration, comparison):
        command.add_argument("--registration", type=Path, required=True)
        command.add_argument("--registration-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    for command, sources in ((registration, ("human-manifest", "human-clock")),
                             (comparison, ("pitch-panel", "stock-score", "candidate-score"))):
        for name in sources:
            command.add_argument(f"--{name}", type=Path, required=True)
            command.add_argument(f"--{name}-sha256", required=True)
    comparison.add_argument("--voice-sha256", required=True)
    registration.set_defaults(run=register)
    comparison.set_defaults(run=score)
    options = cli.parse_args()
    options.run(options)
