"""Prepare human pacing contrasts at the pinned Talker's confirmed stream boundaries."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_expresso_read_pairs import SPEAKER_FOLDS, STYLES, load_waveforms, to_model_wav
from stream_stop_guard import SOURCE_SHA256
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import inspect_model_audio, transcript_digest


def stock_router(server):
    """Run the audited splitter with marker emissions and no acoustic model."""
    if digest(server) != SOURCE_SHA256["talker220_server.py"]:
        raise ValueError("Expected the pinned original segment router")
    supported = ("SENT_END", "MINLEN", "MAXC", "CLAUSE")
    body = []
    for node in ast.parse(server.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == "MultiSession":
            body.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(name, ast.Name) and name.id in supported
                                               for name in node.targets):
            body.append(node)
    namespace = {"re": re, "threading": threading, "time": time, "np": np, "core": None}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(server), "exec"), namespace)

    @lru_cache(maxsize=16384)
    def split(text):
        segments, frames = [], []
        marker = b"\xff\x7f"

        class Session:
            def __init__(self, core, language, voice, emit):
                self.text = ""
                self.final = False
                self.finished = False
                self.emit = emit
                self.stats = {}

            def add_text(self, value):
                self.text += value

            def finish(self):
                self.final = True

            def run(self):
                if not self.final:
                    raise ValueError("Complete-text routing needs a finished input segment")
                self.finished = True
                segments.append(self.text)
                self.emit(marker)

        namespace["T"] = SimpleNamespace(Session=Session)
        session = namespace["MultiSession"]("en", None, frames.append)
        session.add_text(text)
        session.finish()
        session.run()
        if "".join(segments) != text or frames[::2] != [marker] * len(segments):
            raise ValueError("Pinned router changed segmentation or the order of boundary emissions")
        gap_frames = frames[1::2]
        if any(frame != bytes(5760) for frame in gap_frames) or len(gap_frames) != len(segments) - 1:
            raise ValueError("Pinned router changed its 120 ms gap")
        return tuple(segments)

    return split


def boundary_positions(segments):
    found = []
    count = 0
    for number, segment in enumerate(segments[:-1]):
        count += len(words(segment))
        suffix = segment.rstrip()[-1:]
        kind = {"?": "question", "!": "exclamation", ".": "sentence"}.get(suffix, "clause")
        found.append({"right_word": count, "kind": kind, "segment_words": len(words(segment)), "number": number})
    return found


def add_ears(args, split, excluded, used_audio, reviewed, pairs, counts, missing):
    path, pin = args.ears
    manifest_path = Path(path)
    source = read_pinned(manifest_path, pin)
    variants = defaultdict(dict)
    for row in source["samples"]:
        style = row["style"]
        if style not in ("regular", "whisper"):
            continue
        text = row["text_verbatim"].strip()
        try:
            validate_speech_text(text)
            script = transcript_digest(text)
        except ValueError:
            missing["ears_text_outside_native_domain"] += 1
            continue
        if script not in excluded:
            variants[row["speaker_id"], script].setdefault(style, row)
    for (speaker, script), styles in sorted(variants.items()):
        if styles.keys() != {"regular", "whisper"}:
            missing["ears_missing_style"] += 1
            continue
        neutral, directed = (styles[style] for style in ("regular", "whisper"))
        cuts = boundary_positions(split(neutral["text_verbatim"].strip()))
        if not cuts:
            missing["ears_no_native_boundary"] += 1
            continue
        if cuts != boundary_positions(split(directed["text_verbatim"].strip())):
            missing["ears_router_boundary_mismatch"] += 1
            continue
        takes, pcm_hashes = [], set()
        for row in (neutral, directed):
            audio = row["audio"]
            path = (manifest_path.parent / audio["path"]).resolve()
            if digest(path) != audio["sha256"]:
                raise ValueError(f"EARS evaluation audio changed: {path}")
            frames, pcm = inspect_model_audio(path)
            if (frames, pcm) != (audio["frames"], audio["pcm_sha256"]):
                raise ValueError(f"EARS decoded PCM changed: {path}")
            pcm_hashes.add(pcm)
            takes.append({"parent": row["id"], "speaker": speaker, "review_stratum": row["style"],
                          "annotation": row["text_verbatim"].strip(), "seconds": frames / 24000,
                          "playback": {"file": str(path), "sha256": audio["sha256"]}})
        if len(pcm_hashes) != 2 or not pcm_hashes.isdisjoint(used_audio):
            missing["ears_duplicate_audio"] += 1
            continue
        used_audio.update(pcm_hashes)
        reviewed.extend(takes)
        pairs.append({"neutral": neutral["id"], "directed": directed["id"], "style": "whisper",
                      "script_sha256": script, "speaker": speaker, "split": "dev",
                      "evaluation_corpus": "ears", "boundaries": cuts})
        counts["dev"] += len(cuts)


def prepare(args):
    read_corpus = read_pinned(args.corpus, args.corpus_sha256)
    old = read_pinned(args.holdouts, args.holdouts_sha256)
    excluded = set(old["text_sha256"])
    for registered_path, pin in args.exclude:
        prior = read_pinned(Path(registered_path), pin)
        excluded.update(case["text_sha256"] for case in prior["cases"].values())
    prior = None
    prior_pin = None
    if args.independent_of:
        path, prior_pin = args.independent_of
        prior_path = Path(path)
        prior = read_pinned(prior_path, prior_pin)
        excluded.update(transcript_digest(row["annotation"]) for row in prior["review"])
    excluded.update(transcript_digest(sample["text_verbatim"]) for sample in read_corpus["samples"]
                    if prior is not None or sample["split"] != "train")
    artifacts = read_corpus["sources"]["expresso-read"]["artifacts"]
    shards = {}
    for entry in artifacts:
        shard = args.corpus.parent / entry["path"]
        if digest(shard) != entry["sha256"]:
            raise ValueError(f"Expresso audio shard changed: {shard}")
        shards[shard] = entry["sha256"]
    split = stock_router(args.server)
    locations, shifts = defaultdict(dict), {}
    for processed, shard in enumerate(sorted(shards), 1):
        table = pq.read_table(shard, columns=["id", "text", "speaker_id", "style"])
        for offset, row in enumerate(table.to_pylist()):
            text = (row["text"] or "").strip()
            speaker, style = row["speaker_id"], row["style"]
            if not text or speaker not in SPEAKER_FOLDS or style not in STYLES:
                continue
            try:
                validate_speech_text(text)
                script = transcript_digest(text)
            except ValueError:
                continue
            fold = "dev" if prior is not None or int(script[:8], 16) % 4 == 0 else "train"
            if script in excluded or SPEAKER_FOLDS[speaker] != fold:
                continue
            cuts = boundary_positions(split(text))
            if not cuts or any(cut["segment_words"] < 1 for cut in cuts):
                continue
            group = (speaker, script)
            locations[group].setdefault(style, (shard, offset, {**row, "text": text}))
            shifts[row["id"]] = cuts
        print(f"shard {processed}/{len(shards)} {shard.name}", flush=True)

    groups = [(speaker, script, styles) for (speaker, script), styles in sorted(locations.items())
              if "default" in styles and len(styles) > 1]
    raw = load_waveforms(shards, groups)
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    reviewed, pairs = [], []
    missing, counts = Counter(), Counter()
    used_audio = set(old["pcm_sha256"])
    if prior is not None:
        for row in prior["review"]:
            audio = prior_path.parent / row["playback"]["file"]
            if digest(audio) != row["playback"]["sha256"]:
                raise ValueError(f"Previous boundary recording changed: {audio}")
            used_audio.add(inspect_model_audio(audio)[1])
    for speaker, script, styles in groups:
        neutral_name = styles["default"][2]["id"]
        boundary = shifts[neutral_name]
        takes = {}
        for style, (shard, offset, row) in sorted(styles.items(), key=lambda item: (item[0] != "default", item[0])):
            if shifts[row["id"]] != boundary:
                missing["different_router_boundaries"] += 1
                continue
            wave = to_model_wav(raw[shard, offset], min_seconds=3., max_seconds=24.)
            if wave is None:
                missing["source_pcm_duration_or_format"] += 1
                if style == "default":
                    break
                continue
            identifier = row["id"]
            file = f"audio/{sha256(identifier.encode()).hexdigest()}.wav"
            path = args.out / file
            with path.open("xb") as stream:
                stream.write(wave)
            samples, pcm = inspect_model_audio(path)
            if pcm in used_audio:
                path.unlink()
                missing["duplicate_audio"] += 1
                if style == "default":
                    break
                continue
            used_audio.add(pcm)
            takes[style] = {"parent": identifier, "speaker": speaker, "review_stratum": style,
                            "annotation": row["text"], "seconds": samples / 24000,
                            "playback": {"file": file, "sha256": digest(path)}}
        if "default" not in takes or len(takes) < 2:
            for row in takes.values():
                (args.out / row["playback"]["file"]).unlink()
            continue
        reviewed.extend(takes.values())
        for style, row in takes.items():
            if style != "default":
                pairs.append({"neutral": takes["default"]["parent"], "directed": row["parent"],
                              "style": style, "script_sha256": script, "split": SPEAKER_FOLDS[speaker],
                              "speaker": speaker, "boundaries": boundary,
                              **({"evaluation_corpus": "expresso"} if prior is not None else {})})
                counts[SPEAKER_FOLDS[speaker]] += len(boundary)

    if args.ears:
        ears_excluded = excluded | {row["script_sha256"] for row in pairs}
        add_ears(args, split, ears_excluded, used_audio, reviewed, pairs, counts, missing)
    if not counts["dev"] or (prior is None and not counts["train"]):
        raise ValueError("Need independent script and speaker folds for segment duration fits")
    scope = ("Independent human pacing contrasts at confirmed Talker segment boundaries" if prior is not None
             else "Expresso paired human recordings at confirmed Talker segment text boundaries")
    write_json(args.out / "manifest.json", {
        "scope": scope,
        "review": reviewed, "pairs": pairs, "candidate_boundaries_by_split": counts, "omissions": missing,
        "corpus_sha256": args.corpus_sha256, "holdouts_sha256": args.holdouts_sha256,
        "server_sha256": digest(args.server), "exclusions": [pin for _, pin in args.exclude],
        "source_sha256": digest(Path(__file__)),
        **({"independent_of_sha256": prior_pin, "ears_sha256": args.ears[1] if args.ears else None}
           if prior is not None else {}),
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--server", type=Path, required=True)
    for name in ("corpus", "holdouts"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--exclude", action="append", nargs=2, default=[], metavar=("REGISTRATION", "SHA256"))
    cli.add_argument("--independent-of", nargs=2, metavar=("PREVIOUS_MANIFEST", "SHA256"),
                     help="Prepare only fresh scripts and held readers for the frozen model.")
    cli.add_argument("--ears", nargs=2, metavar=("EARS_MANIFEST", "SHA256"),
                     help="Add untouched EARS regular–whisper pairs to independent evaluation.")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.ears and not args.independent_of:
        cli.error("EARS is available only for independent evaluation")
    prepare(args)
