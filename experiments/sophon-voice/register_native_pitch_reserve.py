"""Seal original Talker word scripts outside pitch fitting and protected evaluations."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from native_pitch_directives import COMMANDS, HOP, SAMPLE_RATE, choose_focus
from prepare_delivery_word_pitch import index
from prepare_talker_word_alignment import anchors_on_reference
from training_suite.training.sophon_voice.data import transcript_digest


def run(args):
    fitted = read_pinned(args.fitted, args.fitted_sha256)
    stock = read_pinned(args.stock, fitted["stock_sha256"])
    clocks = read_pinned(args.clocks, fitted["stock_clock_sha256"])
    broad = read_pinned(args.broad, args.broad_sha256)
    word = read_pinned(args.word, args.word_sha256)
    protected = {record["text_sha256"] for group in broad["by_style"].values() for record in group["links"].values()}
    protected.update(item["text_sha256"] for item in word["pairs"])
    used_scripts = {case["script_sha256"] for case in fitted["cases"].values()}
    used_pcm = {case["stock_sha256"] for case in fitted["cases"].values()}
    recognized = index(clocks["rows"], "parent")
    cases, trajectories, identities, excluded = {}, {}, {}, {}
    all_scripts, all_pcm = set(), set()
    for row in stock["rows"]:
        name, text = row["id"], row["tagged_text"]
        script = transcript_digest(text)
        waveform_sha = row["waveform_sha256"]
        if name in fitted["cases"] or script in used_scripts or waveform_sha in used_pcm:
            reason = "pitch_fit_overlap"
        elif script in protected:
            reason = "protected_evaluation_overlap"
        elif script in all_scripts or waveform_sha in all_pcm:
            reason = "duplicate_check_source"
        else:
            reason = None
        if reason:
            excluded[name] = reason
            continue
        all_scripts.add(script)
        all_pcm.add(waveform_sha)
        source = recognized[name]
        pcm_samples = row["replay_samples"]
        path = args.stock.parent / f"{name}.safetensors"
        if (row["language"] != "en" or not row["native_replay_exact"] or pcm_samples % HOP
                or waveform_sha != row["replay_sha256"] or waveform_sha != source["hash"]
                or round(source["seconds"] * SAMPLE_RATE) != pcm_samples
                or digest(path) != row["latent_sha256"] or digest(path.with_suffix(".wav")) != waveform_sha):
            raise ValueError(f"reserve stock data differs from its pinned alignment: {name}")
        lexical = words(text)
        focus = choose_focus(name, lexical, anchors_on_reference(lexical, source), pcm_samples)
        cases[name] = {"cohort": "validation", "script_sha256": script, "text": text, "language": row["language"],
                       "stock_sha256": waveform_sha, "focus": focus}
        trajectories[name] = {"path": str(path.resolve()), "latent_sha256": row["latent_sha256"],
                              "waveform_sha256": waveform_sha, "samples": pcm_samples}
        identities[name] = {"cohort": "validation", "script_sha256": script, "trajectory": name}
    if not cases or len(cases) + len(excluded) != len(stock["rows"]):
        raise ValueError("the reserve must account for every original stock script")
    counts = Counter("qualifies" if case["focus"] else "stock_only" for case in cases.values())
    args.out.mkdir(mode=0o700)
    source_digest = digest(Path(__file__))
    trajectory_path = args.out / "trajectories.json"
    write_json(trajectory_path, {"scope": "Original Talker reserve trajectories outside fitted word-pitch scripts.",
                                 "source_sha256": source_digest, "sources": {"stock": fitted["stock_sha256"]},
                                 "trajectories": trajectories, "examples": identities})
    write_json(args.out / "directives.json", {
        "scope": "New optimizer check scripts for an existing pitch intervention, with one verified stock word interior.",
        "source_sha256": source_digest, "trajectories_sha256": digest(trajectory_path),
        "fitted_directive_sha256": args.fitted_sha256, "stock_sha256": fitted["stock_sha256"],
        "stock_clock_sha256": fitted["stock_clock_sha256"], "protected_sources": {"broad": args.broad_sha256, "word": args.word_sha256},
        "counts": {"validation": dict(counts)}, "commands_st": COMMANDS, "hop_samples": HOP, "sample_rate_hz": SAMPLE_RATE,
        "cases": cases, "excluded": excluded,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "clocks", "fitted", "broad", "word", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fitted", "broad", "word"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
