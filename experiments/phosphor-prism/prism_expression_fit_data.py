"""Verify and materialize the native Prism expression pilot's audio supervision."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path
from threading import Event
import wave

from training_suite.sophon_native_server import _speech_prompt
from training_suite.sophon_speech import MARKUP, validate_speech_text


@dataclass(frozen=True)
class ExpressionExample:
    name: str
    split: str
    style: str
    level: int
    input_sha256: str
    pcm: bytes
    request: str
    verbatim: str
    response: str
    task: str = "fixed_reading"
    role_contrast: str | None = None
    affect_enabled: bool = False

    def messages(self, prompt):
        return [{"role": "system", "content": _speech_prompt(prompt, self.level, self.affect_enabled)},
                {"role": "user", "content": ""}]


def _audio(root, name, sha256):
    if Path(name).name != name:
        raise ValueError("expression audio must be local to its manifest")
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"expression audio digest changed: {name}")
    return data


def load_examples(render_manifest, screening_receipt):
    renders = json.loads(render_manifest.read_text())
    screen = json.loads(screening_receipt.read_text())["curriculum"]
    screened = {group["id"]: group for group in screen["groups"]}
    if len(screened) != len(screen["groups"]) or set(screened) != {group["id"] for group in renders["groups"]}:
        raise ValueError("the expression screen must cover each named render group exactly once")
    if len(screened) != len(renders["groups"]):
        raise ValueError("duplicate expression render group")

    splits = {"train": [], "validation": [], "holdout": []}
    partitions = {}
    lines = set()
    role_contrasts = {}
    for group in renders["groups"]:
        name, split, style = (group[key] for key in ("id", "split", "style"))
        task = group.get("task", "fixed_reading")
        if task not in {"fixed_reading", "conversational_reply"}:
            raise ValueError(f"unknown expression task for {name}: {task}")
        check = screened[name]
        digest = group["request_sha256"]
        source = _audio(render_manifest.parent, group["request_file"], digest)
        levels = set(group["variants"])
        if (check["split"] != split or check["style"] != style or check["input_sha256"] != digest
                or check["request"]["expected"] != group["spoken_request"]
                or levels not in ({"0", "2", "4"}, {"0", "1", "2", "3", "4"}) or set(check["targets"]) != levels):
            raise ValueError(f"expression evidence does not match {name}")
        line = group["verbatim"].casefold()
        if line in lines:
            raise ValueError(f"expression source line is reused: {name}")
        lines.add(line)
        with wave.open(io.BytesIO(source), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16_000, 1, 2):
                raise ValueError("expression input must be 16 kHz mono PCM16")
            pcm = wav.readframes(wav.getnframes())
        if not pcm or len(pcm) > 16_000 * 2 * 20:
            raise ValueError("expression input must fit the native acoustic turn budget")
        targets = []
        for level, asset in group["variants"].items():
            target = check["targets"][level]
            media_digest = asset["waveform_sha256"]
            _audio(render_manifest.parent, asset["file"], media_digest)
            for identity in (digest, media_digest):
                if partitions.setdefault(identity, split) != split:
                    raise ValueError("expression audio crosses training and evaluation splits")
            reply, verbatim = asset["text"], group["verbatim"]
            validate_speech_text(reply)
            if (target["audio_sha256"] != media_digest or target["expected"] != verbatim
                    or MARKUP.sub("", reply).strip() != verbatim):
                raise ValueError(f"expression cue changed the spoken target for {name}")
            if check["request"]["wer"] == 0 and target["wer"] == 0:
                targets.append(ExpressionExample(name, split, style, int(level), digest, pcm,
                                                 group["spoken_request"], verbatim, reply, task, group.get("role_contrast")))
        # Same words at multiple levels form the supervision.
        eligible = any(s.level == 0 for s in targets) and any(s.level > 0 for s in targets)
        if contrast := group.get("role_contrast"):
            contrast_split, members = role_contrasts.setdefault(contrast, (split, {}))
            if contrast_split != split or name not in {f"{contrast}-perform", f"{contrast}-review"}:
                raise ValueError(f"role contrast crosses splits or has an invalid member: {name}")
            members[name] = targets if eligible else []
        elif eligible:
            splits[split].extend(targets)
    for contrast, (split, members) in role_contrasts.items():
        if len(members) != 2:
            raise ValueError(f"missing member in role contrast {contrast}")
        if all(members.values()):
            for targets in members.values():
                splits[split].extend(targets)
    if not all(splits.values()):
        raise ValueError("each expression split requires a lexical pair with a flat control")
    return splits



def load_affect_selection_examples(receipt, evidence_sha256):
    """Admit exactly audited native spoken requests without weakening held-out coverage."""
    from training_suite.sophon_affect import GRADES, STYLES, split_affect

    evidence = receipt / "lexical-evidence.sha256"
    if hashlib.sha256(evidence.read_bytes()).hexdigest() != evidence_sha256:
        raise ValueError("The contextual affect lexical evidence manifest changed")
    required = {"registration.json", "requests.json", "whisper-input.json", "whisper.json", "lexical-admission.json"}
    verified = set()
    for line in evidence.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        path = Path(filename.strip()).resolve()
        if path.parent != receipt.resolve() or path.name not in required or path.name in verified:
            raise ValueError("Unexpected or duplicate contextual affect receipt artifact")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Contextual affect receipt artifact changed: {path.name}")
        verified.add(path.name)
    if verified != required:
        raise ValueError("Contextual affect lexical evidence is incomplete")
    registration = json.loads((receipt / "registration.json").read_text())["rows"]
    capture = json.loads((receipt / "requests.json").read_text())
    if capture["registration_sha256"] != hashlib.sha256((receipt / "registration.json").read_bytes()).hexdigest():
        raise ValueError("Contextual request recording registration changed")
    recordings = {row["id"]: row for row in capture["rows"]}
    screen = json.loads((receipt / "whisper.json").read_text())
    if screen["catalog_sha256"] != hashlib.sha256((receipt / "whisper-input.json").read_bytes()).hexdigest():
        raise ValueError("Contextual affect ASR input catalog changed")
    words = {row["id"]: row for row in screen["rows"]}
    admission = json.loads((receipt / "lexical-admission.json").read_text())
    ids = {row["id"] for row in registration}
    if (set(recordings) != ids or set(words) != ids or len(registration) != len(ids)
            or len(capture["rows"]) != len(ids) or len(screen["rows"]) != len(ids)
            or set(admission["accepted"]) | set(admission["rejected"]) != ids):
        raise ValueError("Contextual affect input coverage differs from registration")
    expected_accepted = {row["id"] for row in words.values() if row["word_error_rate"] == 0}
    if set(admission["accepted"]) != expected_accepted or set(admission["rejected"]) != ids - expected_accepted:
        raise ValueError("Contextual affect word admission differs from independent ASR results")
    splits = {"train": [], "validation": [], "holdout": []}
    partition = {"fit": "train", "internal-calibration": "validation", "separate-validation": "holdout"}
    coverage = {name: set() for name in splits}
    waveform_partitions = {}
    for row in registration:
        name = row["id"]
        recording, observed = recordings[name], words[name]
        if (recording["status"] != "captured" or recording["request"] != row["request"]
                or observed["input_sha256"] != recording["sha256"]
                or observed["reference"] != " ".join(MARKUP.sub("", row["request"]).split())):
            raise ValueError(f"Contextual affect recording identity differs: {name}")
        if waveform_partitions.setdefault(recording["sha256"], row["partition"]) != row["partition"]:
            raise ValueError("Identical contextual request audio crosses partitions")
        path = Path(recording["file"]).resolve()
        if path.parent != (receipt / "requests").resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != recording["sha256"]:
            raise ValueError(f"Contextual affect request audio changed: {name}")
        if name not in expected_accepted:
            continue
        reply = row["response"]
        control, plain = split_affect(reply)
        if plain != row["spoken_reply"] or (control.as_dict() if control else None) != (
                {"style": row["style"], "grade": row["grade"]} if row["style"] != "neutral" else None):
            raise ValueError(f"Contextual affect label changed spoken wording: {name}")
        validate_speech_text(reply)
        with wave.open(str(path), "rb") as handle:
            if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16_000, 1, 2):
                raise ValueError(f"Invalid native request format: {name}")
            pcm = handle.readframes(handle.getnframes())
        if not pcm or len(pcm) > 16_000 * 2 * 20:
            raise ValueError(f"Contextual affect request exceeds native acoustic budget: {name}")
        split = partition[row["partition"]]
        coverage[split].add((row["style"], row["grade"]))
        splits[split].append(ExpressionExample(name, split, row["style"], 2, recording["sha256"], pcm,
                                              row["request"], plain, reply,
                                              "fixed_reading" if row["mode"] == "reading" else "conversational_reply",
                                              affect_enabled=True))
    required_controls = {(style, grade) for style in STYLES for grade in GRADES} | {("neutral", "none")}
    for name in ("train", "holdout"):
        if missing := required_controls - coverage[name]:
            raise ValueError(f"Contextual affect {name} lacks admitted delivery controls: {sorted(missing)}")
    if not splits["validation"]:
        raise ValueError("Contextual affect calibration has no admitted examples")
    return splits


def materialize_expression_corpus(inputs, output):
    """Join independently screened groups while retaining their assignments."""
    output.mkdir(mode=0o700)
    renders, screens, sources = [], [], []
    for manifest, screen in inputs:
        render_bytes, screen_bytes = manifest.read_bytes(), screen.read_bytes()
        groups = json.loads(render_bytes)["groups"]
        evidence = json.loads(screen_bytes)["curriculum"]["groups"]
        for group in groups:
            names = [group["request_file"], *(asset["file"] for asset in group["variants"].values())]
            for name in dict.fromkeys(names):
                if Path(name).name != name:
                    raise ValueError("expression audio must be local to its manifest")
                (output / name).symlink_to((manifest.parent / name).resolve(strict=True))
        renders.extend(groups)
        screens.extend(evidence)
        sources.append({"renders": str(manifest.resolve()), "screen": str(screen.resolve()),
                        "renders_sha256": hashlib.sha256(render_bytes).hexdigest(),
                        "screen_sha256": hashlib.sha256(screen_bytes).hexdigest()})
    render_manifest, screen_receipt = output / "renders.json", output / "screen.json"
    render_manifest.write_text(json.dumps({"groups": renders}, indent=2) + "\n")
    screen_receipt.write_text(json.dumps({"curriculum": {"groups": screens}}, indent=2) + "\n")
    splits = load_examples(render_manifest, screen_receipt)
    admitted = {
        split: {"targets": len(samples),
                "recordings": len({sample.input_sha256 for sample in samples}),
                "targets_by_style": dict(Counter(sample.style for sample in samples)),
                "groups": sorted({sample.name for sample in samples})}
        for split, samples in splits.items()
    }
    (output / "admitted.json").write_text(json.dumps({"sources": sources, "splits": admitted}, indent=2) + "\n")
    return splits


def media_for(examples, embed_pcm, *, device=None):
    media = {}
    for example in examples:
        if example.input_sha256 not in media:
            encoded = embed_pcm(example.pcm, Event())
            if encoded is None:
                raise RuntimeError(f"native Omni encoder returned no features for {example.name}")
            if device is not None:
                encoded = replace(encoded, embeddings=encoded.embeddings.detach().to(device),
                                  attention_mask=encoded.attention_mask.to(device))
            media[example.input_sha256] = encoded
    return media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs=2, action="append", type=Path, required=True,
                        metavar=("RENDERS", "SCREEN"), help="Repeat for each screened corpus")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    materialize_expression_corpus(args.input, args.out)


if __name__ == "__main__":
    main()
