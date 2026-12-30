"""Compare original Talker rendering and unprompted ASR on exact English numbers."""

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
from random import Random
import re
from time import monotonic
import wave

import numpy as np
from scipy.signal import resample_poly

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech


LETTERS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
LETTERS["oh"] = "0"

DIGITS = {digit: word for word, digit in LETTERS.items() if word != "oh"}
TEMPLATES = ("The exact count was {}.", "We measured {} samples.", "The upper estimate is {} units.",
             "{} was the balance at closing.", "The recorded total of {} remains valid.")


def freeze(directory, seed):
    directory.mkdir(parents=True, exist_ok=True)
    rng = Random(seed)
    values = []
    for length in (6, 7, 9, 11, 13, 15, 17, 21, 24):
        first = str(rng.randrange(1, 10))
        random_value = first + "".join(str(rng.randrange(10)) for _ in range(length - 1))
        zeros = first + "".join("0" if i % 3 else str(rng.randrange(10)) for i in range(1, length))
        repeated = first + "".join(first if i % 3 else str(rng.randrange(10)) for i in range(1, length))
        values.extend((random_value, zeros, repeated))
    if seed == 23905277:
        values += ["-8051703392", "+76746000421", "-8097000.0240", "4909248945.806"]
    else:
        values.extend(
            f"{sign}{rng.randrange(10**8, 10**12)}{fraction}"
            for sign, fraction in (("-", ""), ("+", ""), ("-", ".0040"), ("", f".{rng.randrange(10, 1000):03d}"))
        )
    manifest = directory / "cases.json"
    encoded = json.dumps([{"key": f"{i:02d}", "value": value, "template": rng.choice(TEMPLATES)}
                          for i, value in enumerate(values)], indent=2) + "\n"
    if not manifest.exists():
        manifest.write_text(encoded)
    if manifest.read_text() != encoded:
        raise ValueError("The existing cohort differs from the requested seed.")
    return json.loads(encoded)


def digit_words(group, compress):
    if not compress:
        return " ".join(DIGITS[digit] for digit in group)
    units = []
    for digit, run in groupby(group):
        repeats = sum(1 for _ in run)
        units.append(("", "double ", "triple ")[repeats - 1] + DIGITS[digit])
    return " ".join(units)


def speech_units(text, compress=False):
    match = re.search(r"[+-]?[0-9]+(?:\.[0-9]+)?", text)
    if match is None:
        raise ValueError("The fixture must contain a written number.")
    digits = match[0]
    sign = {"-": "minus ", "+": "plus "}.get(digits[0], "")
    if sign:
        digits = digits[1:]
    whole, _, frac = digits.partition(".")
    groups = [whole[max(0, end - 3):end] for end in range(len(whole), 0, -3)][::-1]
    result = [digit_words(group, compress) for group in groups]
    result[0] = sign + result[0]
    if frac:
        words = [digit_words(frac[i:i + 3], compress) for i in range(0, len(frac), 3)]
        result.extend(["point " + words[0], *words[1:]])
    result[0] = text[:match.start()] + result[0]
    result[-1] += text[match.end():]
    return [value if value.endswith((".", "!", "?")) else value.rstrip() + "." for value in result]


def read_value(heard):
    """Recover attributed digits without dropping zeros or using the reference."""
    words = re.findall(r"[0-9]+(?:\.[0-9]+)?|[a-z]+|[-+]", heard.casefold())
    symbols = []
    repeats = 1
    for index, word in enumerate(words):
        if word in ("double", "triple"):
            repeats = 2 if word == "double" else 3
            continue
        if word in LETTERS:
            symbols.append(LETTERS[word] * repeats)
        elif word[0].isdigit():
            symbols.append(word * repeats if len(word) == 1 else word)
        elif word in ("minus", "negative", "plus", "positive") and not symbols:
            symbols.append("-" if word in ("minus", "negative") else "+")
        elif word in ("+", "-") and not symbols and index + 1 < len(words) and words[index + 1][0].isdigit():
            symbols.append(word)
        elif word in ("point", "decimal") and symbols:
            symbols.append(".")
        repeats = 1
    return "".join(symbols)


def read_explicit_runs(heard):
    """Decode an explicitly marked repeated digit in a readback transcript."""
    from num2words import num2words

    digits = "|".join(LETTERS)
    counts = {num2words(i).replace("-", " "): i for i in range(4, 100)}
    names = "|".join(sorted(counts, key=len, reverse=True))
    pattern = re.compile(
        rf"\bdigits? (?P<digit>{digits}|[0-9])[,.]?\s+"
        rf"repeat(?:ed| it) (?P<count>{names}|[0-9]{{1,2}}) times\b",
    )

    def expand(match):
        digit = read_value(match["digit"])
        spelling = match["count"]
        count = int(spelling) if spelling.isdigit() else counts[spelling]
        return f" {digit * count} " if 4 <= count <= 99 else match[0]

    normalized = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", heard.casefold())
    return read_value(pattern.sub(expand, normalized))


def render(directory, cases, arm, worker, voice):
    synth = SophonSpeech(worker, voice=voice, timeout_s=25, max_audio_seconds=None)
    with (directory / "synthesis.jsonl").open("a", buffering=1) as log:
        for case in cases:
            key, value, template = case["key"], case["value"], case["template"]
            path = directory / f"{arm}-{key}.wav"
            if path.exists():
                continue
            if arm in ("segmented", "dictation"):
                plans = speech_units(template.format(value), compress=arm == "dictation")
            else:
                whole, sep, frac = value.partition(".")
                text = template.format(f"{int(whole):,}" + sep + frac)
                plans = [synth._prepare_text(text, "en")[0]]
            report = {**case, "arm": arm, "segments": plans, "file": path.name}
            start = monotonic()
            try:
                first = None
                frames = []
                for plan in plans:
                    if frames:
                        frames.append(b"\0" * 2640)
                    line = plan.strip()
                    for chunk in synth._stream_frames(line[0].upper() + line[1:], "en", None):
                        if first is None:
                            first = monotonic() - start
                        frames.append(chunk)
                pcm = b"".join(frames)
                if first is None:
                    raise RuntimeError("The Talker returned no speech.")
                with wave.open(str(path), "wb") as output:
                    output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                    output.writeframes(pcm)
                report.update(first_pcm_s=first, render_s=monotonic() - start, audio_s=len(pcm) / (2 * SAMPLE_RATE),
                              sha256=hashlib.sha256(pcm).hexdigest())
            except Exception as exc:
                report.update(error=str(exc))
            print(json.dumps(report), file=log, flush=True)
            print(key, arm, report.get("audio_s", report.get("error")), flush=True)


def recognize(directory, cases, variant):
    from faster_whisper import WhisperModel
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    normalize = EnglishTextNormalizer({})
    model = WhisperModel(variant, device="cpu", compute_type="int8", cpu_threads=5, local_files_only=True)
    by_key = {case["key"]: case for case in cases}
    p = directory / f"readback-{variant}.jsonl"
    finished = {}
    if p.exists():
        for line in p.read_text().splitlines():
            row = json.loads(line)
            finished[row["file"]] = row
    with p.open("a", buffering=1) as log:
        for path in sorted(directory.glob("*.wav")):
            arm, key = path.stem.split("-", 1)
            case = by_key[key]
            with wave.open(str(path), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                    raise ValueError(f"Unexpected PCM format in {path.name}")
                pcm = audio.readframes(audio.getnframes())
            digest = hashlib.sha256(pcm).hexdigest()
            if receipt := finished.get(path.name):
                if receipt.get("pcm_sha256") != digest:
                    raise ValueError(f"Readback exists without a matching PCM digest for {path.name}.")
                continue
            raw = np.frombuffer(pcm, dtype="<i2")
            sample = resample_poly(raw.astype(np.float32) / 32768, 2, 3)
            segments, _ = model.transcribe(sample, language="en", beam_size=4, vad_filter=True,
                                           condition_on_previous_text=False)
            heard = " ".join(segment.text.strip() for segment in segments)
            recognized = read_value(heard) if arm in ("segmented", "dictation") else " ".join(
                re.findall(r"[+-]?[0-9]+(?:\.[0-9]+)?", normalize(heard)))
            row = {**case, "arm": arm, "file": path.name, "pcm_sha256": digest, "heard": heard,
                   "normalized": recognized,
                   "exact": recognized.lstrip("+") == case["value"].lstrip("+")}
            print(json.dumps(row), file=log, flush=True)
            print(variant, key, arm, row["exact"], heard[:200], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "render", "recognize"))
    parser.add_argument("variant", nargs="?")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23905277)
    parser.add_argument("--worker", default="ws://127.0.0.1:19694/tts")
    parser.add_argument("--voice")
    args = parser.parse_args()
    cohort = freeze(args.directory, args.seed)
    if args.action == "render":
        if args.variant not in ("installed", "segmented", "dictation"):
            parser.error("Choose installed, segmented, or dictation for rendering.")
        render(args.directory, cohort, args.variant, args.worker, args.voice)
    elif args.action == "recognize":
        if args.variant not in ("base", "small"):
            parser.error("Choose base or small for recognition.")
        recognize(args.directory, cohort, args.variant)
    else:
        print(len(cohort), hashlib.sha256((args.directory / "cases.json").read_bytes()).hexdigest())
