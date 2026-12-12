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


def prepare(args):
    read_corpus = read_pinned(args.corpus, args.corpus_sha256)
    old = read_pinned(args.holdouts, args.holdouts_sha256)
    excluded = set(old["text_sha256"])
    for registered_path, pin in args.exclude:
        prior = read_pinned(Path(registered_path), pin)
        excluded.update(case["text_sha256"] for case in prior["cases"].values())
    excluded.update(transcript_digest(sample["text_verbatim"]) for sample in read_corpus["samples"] if sample["split"] != "train")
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
            fold = "dev" if int(script[:8], 16) % 4 == 0 else "train"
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
                              "speaker": speaker, "boundaries": boundary})
                counts[SPEAKER_FOLDS[speaker]] += len(boundary)

    if not counts["train"] or not counts["dev"]:
        raise ValueError("Need independent script and speaker folds for segment duration fits")
    write_json(args.out / "manifest.json", {
        "scope": "Expresso paired human recordings at confirmed Talker segment text boundaries",
        "review": reviewed, "pairs": pairs, "candidate_boundaries_by_split": counts, "omissions": missing,
        "corpus_sha256": args.corpus_sha256, "holdouts_sha256": args.holdouts_sha256,
        "server_sha256": digest(args.server), "exclusions": [pin for _, pin in args.exclude],
        "source_sha256": digest(Path(__file__)),
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--server", type=Path, required=True)
    for name in ("corpus", "holdouts"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--exclude", action="append", nargs=2, default=[], metavar=("REGISTRATION", "SHA256"))
    cli.add_argument("--out", type=Path, required=True)
    prepare(cli.parse_args())
