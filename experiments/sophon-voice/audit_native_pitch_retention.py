"""Audit fixed-latent pitch retention with literal text, normalized text, and independent CTC."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import inspect
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.evals.transcription import word_error_rate


def evidence_sources(specs):
    seen = set()
    for name, score_path, score_pin in specs:
        if name in seen:
            raise ValueError(f"duplicate retention cohort: {name}")
        seen.add(name)
        score_path = Path(score_path).resolve()
        score = read_pinned(score_path, score_pin)
        renders_path = score_path.parent / "renders" / "renders.json"
        renders = read_pinned(renders_path, score["renders_sha256"])
        if score["speech"].keys() != renders["cases"].keys() or not score["directive_pitch_probe"]:
            raise ValueError(f"missing archived directive waveforms or scored cases: {name}")
        yield name, score, renders, renders_path.parent


def stage(args):
    waveforms, datasets = {}, {}
    for name, score, renders, folder in evidence_sources(args.evidence):
        cases = {}
        for key, case in renders["cases"].items():
            if case["language"] != "en" or score["speech"][key].keys() != case["arms"].keys():
                raise ValueError(f"retention requires all archived English waveforms: {name}/{key}")
            arms = {}
            for arm, item in case["arms"].items():
                path = folder / item["file"]
                pin = item["waveform_sha256"]
                if digest(path) != pin or score["speech"][key][arm]["waveform_sha256"] != pin:
                    raise ValueError(f"the retained waveform changed: {name}/{key}/{arm}")
                signature = (case["text"], pin)
                if signature not in waveforms:
                    waveforms[signature] = {"parent": f"pitch-{len(waveforms):04d}", "annotation": case["text"],
                                            "review_stratum": name, "speaker": "phosphor-default-clone",
                                            "playback": {"file": str(path), "sha256": pin}}
                arms[arm] = {"ctc_id": waveforms[signature]["parent"], "samples": item["samples"], "sha256": pin}
            cases[key] = {"cohort": case["cohort"], "text": case["text"], "focus": case["focus"], "arms": arms}
        datasets[name] = cases
    write_json(args.out / "ctc-input.json", {"review": list(waveforms.values())})
    write_json(args.out / "binding.json", {"evidence": args.evidence, "ctc_input_sha256": digest(args.out / "ctc-input.json"),
                                           "unique_waveforms": len(waveforms), "datasets": datasets})


def normalized_counts(reference, output, normalizer):
    reference, hypothesis = (normalizer(text).split() for text in (reference, output))
    if not reference:
        raise ValueError("normalized word scoring requires spoken reference words")
    # The normalizer defines tokens, including numerals with decimal points.
    previous = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        row = [i]
        for j, candidate in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (token != candidate)))
        previous = row
    return {"reference": " ".join(reference), "hypothesis": " ".join(hypothesis), "word_edits": previous[-1],
            "reference_words": len(reference)}


def ctc_absolute_rows(rows, clocks, input_rows):
    from math import log2

    from prepare_delivery_word_pitch import MIN_VOICED_FRAMES
    from prepare_talker_word_alignment import anchors_on_reference
    from score_delivery_word_pitch import measure, spans_for

    measured, windows = {}, defaultdict(set)
    for case, row in rows.items():
        for arm, values in row["arms"].items():
            ctc = clocks[values["ctc_id"]]
            related = spans_for(anchors_on_reference(words(row["text"]), ctc), row["focus"]["word_index"], ctc["seconds"])
            if related is not None:
                name = values["ctc_id"]
                windows[name].update(related)
                measured[case, arm] = (name, related)
    recordings = {name: (Path(input_rows[name]["playback"]["file"]), input_rows[name]["playback"]["sha256"], round(clocks[name]["seconds"] * 24000))
                  for name in windows}
    signal = measure(recordings, windows)
    result = []
    for key, row in rows.items():
        absolute = {}
        for arm in row["arms"]:
            if (key, arm) not in measured:
                continue
            name, related = measured[key, arm]
            pitch = [signal[name][span]["pitch_hz"] for span in related]
            if min(map(len, pitch)) >= MIN_VOICED_FRAMES:
                absolute[arm] = [12 * log2(median(region)) for region in pitch]
        result.append({"case": key, "ctc_absolute": absolute})
    return result


def score(args):
    import transformers
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    normalizer = EnglishTextNormalizer({})
    binding = read_pinned(args.binding, args.binding_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    inputs = read_pinned(args.binding.parent / "ctc-input.json", binding["ctc_input_sha256"])
    input_rows = {item["parent"]: item for item in inputs["review"]}
    clocks = {row["parent"]: row for row in ctc["rows"]}
    if (input_rows.keys() != clocks.keys() or len(clocks) != len(ctc["rows"]) or ctc["input_sha256"] != binding["ctc_input_sha256"]
            or any(clocks[name]["hash"] != item["playback"]["sha256"] for name, item in input_rows.items())):
        raise ValueError("CTC audit must cover the complete pinned waveform catalog")

    summary, outputs = {}, {}
    for name, earlier, renders, _ in evidence_sources(binding["evidence"]):
        totals = defaultdict(Counter)
        summaries = defaultdict(Counter)
        cases = binding["datasets"][name]
        for key, entry in cases.items():
            if entry["text"] != renders["cases"][key]["text"]:
                raise ValueError(f"archived reference changed: {name}/{key}")
            stock = earlier["speech"][key]["stock"]
            for arm, record in entry["arms"].items():
                whisper = earlier["speech"][key][arm]
                observed = clocks[record["ctc_id"]]
                reference = entry["text"]
                literal, denominator = whisper["word_edits"], whisper["reference_words"]
                if (whisper["waveform_sha256"] != observed["hash"] or observed["hash"] != record["sha256"]
                        or round(word_error_rate(reference, whisper["transcript"]) * denominator) != literal):
                    raise ValueError(f"old literal result failed exact reproduction: {name}/{key}/{arm}")
                normalized = {"whisper": normalized_counts(reference, whisper["transcript"], normalizer),
                              "ctc": normalized_counts(reference, observed["decoded"], normalizer)}
                bucket = totals[entry["cohort"], arm]
                bucket.update(takes=1, literal_edits=literal, literal_reference_words=denominator)
                bucket.update(**{f"{model}_{field}": value["word_edits" if field == "edits" else "reference_words"]
                                 for model, value in normalized.items() for field in ("edits", "words")})
                record.update(whisper=whisper["transcript"], ctc_decoded=observed["decoded"], normalized=normalized,
                              literal_edits=literal, literal_reference_words=denominator,
                              clone_cosine_delta=whisper["baked_voice_cosine"] - stock["baked_voice_cosine"])
        for (cohort, arm), counts in totals.items():
            summaries[cohort][arm] = counts
        summary[name] = dict(summaries)
        outputs[name] = cases
        print(f"audited {name} {len(cases)} cases", flush=True)

    pitch = None
    if "interpolation" in outputs:
        from compare_native_pitch_directive_review import compare

        pitch = compare(ctc_absolute_rows(outputs["interpolation"], clocks, input_rows), "ctc_absolute")
    write_json(args.out, {"scope": "Literal Whisper results and standard normalized English transcript comparison on the same pinned audio.",
                          "binding_sha256": args.binding_sha256, "ctc_sha256": args.ctc_sha256,
                          "normalizer": {"method": "Whisper EnglishTextNormalizer with an empty spelling map",
                                         "library": transformers.__version__,
                                         "source_sha256": digest(Path(inspect.getfile(EnglishTextNormalizer)))},
                          "summary": summary, "cases": outputs, "independent_ctc_pitch": pitch})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    registration = commands.add_parser("stage")
    registration.set_defaults(command=stage)
    registration.add_argument("--evidence", nargs=3, action="append", required=True, metavar=("NAME", "SCORE", "SHA256"))
    registration.add_argument("--out", type=Path, required=True)
    scorer = commands.add_parser("score")
    scorer.set_defaults(command=score)
    for name in ("binding", "ctc", "out"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    for name in ("binding", "ctc"):
        scorer.add_argument(f"--{name}-sha256", required=True)
    args = cli.parse_args()
    args.command(args)
