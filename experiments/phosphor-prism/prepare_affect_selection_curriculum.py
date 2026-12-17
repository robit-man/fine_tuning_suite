"""Register and produce native spoken requests for contextual learned-affect alignment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import wave

from training_suite.sophon_affect import GRADES, STYLES, split_affect
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16, validate_speech_text


DESCRIPTIONS = {
    "anger": "angry", "breath": "breathy", "cadence": "rhythmic", "fear": "fearful",
    "intimate": "intimate and tender", "joy": "joyful", "laugh": "laughing",
    "relief": "relieved", "restraint": "emotionally restrained", "sadness": "sad",
    "sigh": "sighing", "sly": "sly and knowing", "speech_laugh": "laughing through the words",
    "suggestive": "suggestive", "sultry": "sultry", "surprise": "surprised",
    "teasing": "teasing", "whisper": "whispered",
}
PARTITIONS = {"fit", "internal-calibration", "separate-validation"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def target(style, grade, words):
    text = words if style == "neutral" else f"[affect={style}:{grade}] {words}"
    cue, plain = split_affect(text)
    if plain != words or ((cue is None) != (style == "neutral")):
        raise ValueError("Delivery metadata changed the spoken wording")
    validate_speech_text(plain)
    return text


def provider_rows(path, expected):
    if digest(path) != expected:
        raise ValueError("Provider label receipt changed")
    rows = json.loads(path.read_text())["rows"]
    templates = (
        lambda level, style, line: f"Read the following line in a {level} {style} voice: {line}",
        lambda level, style, line: f"For this recording, give the line a {level} {style} delivery. {line}",
        lambda level, style, line: f"Say these exact words, making your delivery {level} {style}: {line}",
        lambda level, style, line: f"I'd like to hear this sentence with a {level} {style} delivery. {line}",
    )
    output = []
    for row in rows:
        style, grade, words = row["style"], row["grade"], row["text"]
        if style not in STYLES or grade not in GRADES or row["partition"] not in PARTITIONS:
            raise ValueError(f"Unsupported learned cue label: {row['id']}")
        name = f"provider-{row['id']}-{grade}"
        index = int(sha256(name.encode()).hexdigest(), 16) % len(templates)
        level = "slightly" if grade == "light" else "strongly"
        request = templates[index](level, DESCRIPTIONS[style], words)
        output.append({"id": name, "family": "provider-" + row["family"], "partition": row["partition"],
                       "mode": "reading", "style": style, "grade": grade, "request": request, "spoken_reply": words,
                       "response": target(style, grade, words), "provenance": "prior provider-registered graded delivery",
                       "source_sha256": row["source_sha256"]})
    return output


def dialogue_rows(path):
    output = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            style, grade, partition, mode = (row[key] for key in ("style", "grade", "partition", "mode"))
            if (style not in {*STYLES, "neutral"} or grade not in (GRADES if style != "neutral" else ("none",))
                    or partition not in PARTITIONS or mode not in ("reading", "conversation")):
                raise ValueError(f"Invalid authored alignment example: {row}")
            user, words = row["user"], row["assistant"]
            name = "dialogue-" + sha256(user.encode()).hexdigest()[:16]
            output.append({"id": name, "family": name, "partition": partition, "mode": mode,
                           "style": style, "grade": grade, "request": user, "spoken_reply": words,
                           "response": target(style, grade, words), "provenance": "authored broad contextual alignment"})
    return output


def register(args):
    rows = provider_rows(args.provider_summary, args.provider_sha256) + dialogue_rows(args.dialogue)
    families, words, requests = defaultdict(set), defaultdict(set), defaultdict(set)
    counts = Counter()
    for row in rows:
        partition = row["partition"]
        families[row["family"]].add(partition)
        words[row["spoken_reply"].casefold()].add(partition)
        requests[row["request"].casefold()].add(partition)
        counts[partition, row["style"], row["grade"]] += 1
    if len({row["id"] for row in rows}) != len(rows) or any(len(x) > 1 for group in (families, words, requests) for x in group.values()):
        raise ValueError("A context family, exact request, or target line leaked across partitions")
    for partition in ("fit", "separate-validation"):
        if any(not counts[partition, style, grade] for style in STYLES for grade in GRADES) or not counts[partition, "neutral", "none"]:
            raise ValueError(f"Missing style/grade coverage in {partition}")
    report = {"scope": "Training registration, not acoustic or contextual pass evidence. Provider-backed explicit delivery "
                       "labels preserve their original partitions. Newly authored independent scenarios cover all 18 styles, "
                       "both grades, neutral speech and ordinary conversation. Preserve existing action and speech-meaning retention replay.",
              "provider_summary_sha256": args.provider_sha256, "dialogue_sha256": digest(args.dialogue),
              "counts": [{"partition": partition, "style": style, "grade": grade, "count": count}
                         for (partition, style, grade), count in sorted(counts.items())],
              "rows": rows}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / "registration.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("Existing immutable registration differs; use a new receipt")
    write(path, report)
    print(json.dumps({"rows": len(rows), "partitions": Counter(row["partition"] for row in rows),
                      "style_count": len({row["style"] for row in rows}), "sha256": digest(path)}), flush=True)
    return report


def render(args, report):
    voices = json.loads(args.voice_map.read_text()) if args.voice_map else {partition: [args.voice] for partition in PARTITIONS}
    if set(voices) != PARTITIONS or any(not isinstance(pool, list) or not pool for pool in voices.values()):
        raise ValueError("Provide nonempty caller voice pools for all three partitions")
    path = args.out / "requests.json"
    previous = {row["id"]: row for row in json.loads(path.read_text())["rows"]} if path.exists() else {}
    written = []
    audio = args.out / "requests"
    audio.mkdir(mode=0o700, exist_ok=True)
    for row in report["rows"]:
        file = audio / (row["id"] + ".wav")
        pool = voices[row["partition"]]
        voice = pool[int(sha256(row["id"].encode()).hexdigest(), 16) % len(pool)]
        old = previous.get(row["id"])
        if (old and old.get("status") == "captured" and old["request"] == row["request"]
                and old.get("voice") == voice and file.is_file() and digest(file) == old["sha256"]):
            receipt = old
        else:
            try:
                worker = SophonSpeech(args.worker_url, voice=voice, timeout_s=60)
                pcm = render_sophon_pcm16(worker, row["request"], "en", sample_rate=16_000)
                if not pcm:
                    raise ValueError("Native Talker returned empty PCM")
                with wave.open(str(file), "wb") as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(16_000)
                    output.writeframes(pcm)
                receipt = {"id": row["id"], "request": row["request"], "file": str(file), "sha256": digest(file),
                           "samples": len(pcm) // 2, "voice": voice, "status": "captured"}
            except Exception as error:
                receipt = {"id": row["id"], "request": row["request"], "status": "failed", "voice": voice, "error": str(error)}
        written.append(receipt)
        write(path, {"scope": "Original native Talker request recordings, pending independent lexical admission",
                     "registration_sha256": digest(args.out / "registration.json"), "rows": written})
        print(f"request {len(written)}/{len(report['rows'])} {row['id']} {receipt['status']}", flush=True)
    if any(row["status"] != "captured" for row in written):
        raise RuntimeError("Some native request recordings failed; see the durable receipt")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--provider-summary", required=True, type=Path)
    parser.add_argument("--provider-sha256", required=True)
    parser.add_argument("--dialogue", default=Path(__file__).with_name("affect_selection_dialogue.tsv"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker-url")
    parser.add_argument("--voice")
    parser.add_argument("--voice-map", type=Path)
    args = parser.parse_args()
    registration = register(args)
    if args.worker_url:
        render(args, registration)
