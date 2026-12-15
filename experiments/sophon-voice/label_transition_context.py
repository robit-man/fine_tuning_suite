"""Label short acoustic contexts around independently timed training words."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_word_onset_texture import local_band_power, measure
from compare_eleven_word_boundaries import read_rows, summary
from package_eleven_word_boundaries import envelope

from training_suite.sophon_speech import MARKUP

CLASSES = {
    "vowel": "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW",
    "stop": "B D G K P T",
    "fricative": "DH F HH S SH TH V Z ZH",
    "affricate": "CH JH",
    "nasal": "M N NG",
    "approximant": "L R W Y",
}
PHONE_CLASS = {phone: group for group, phones in CLASSES.items() for phone in phones.split()}


def dictionary(path):
    """Keep pronunciation ambiguity visible. These are text labels, never forced alignments."""
    result = {}
    for line in path.read_text().splitlines():
        key, *phones = line.split()
        if phones:
            tags = [PHONE_CLASS.get(p.rstrip("012"), "unknown") for p in phones]
            result.setdefault(key.split("(")[0].lower(), set()).add((tags[0], tags[-1]))
    return result


def edge(mapping, token, index):
    labels = {pair[index] for pair in mapping.get(token, ())}
    return next(iter(labels)) if len(labels) == 1 else "unknown"


def section(x):
    if len(x) != 960:
        raise ValueError("Require a complete 40 ms window")
    centered = x - np.mean(x)
    power = np.square(np.abs(np.fft.rfft(centered * np.hanning(960))))
    hz = np.fft.rfftfreq(960, 1 / 24000)

    def band(lo, hi):
        return float(power[(hz >= lo) & (hz < hi)].sum())

    # Normalized autocorrelation in a fixed lag range. This measures periodicity,
    # not speaker pitch or a discrete voiced/unvoiced decision.
    lag = np.arange(60, 301)
    products = np.correlate(centered, centered, "full")[959 + lag]
    cumulative = np.r_[0.0, np.cumsum(centered**2)]
    norm = np.sqrt(cumulative[960 - lag] * (cumulative[-1] - cumulative[lag]))
    periodicity = (products / np.maximum(norm, 1e-10)).max()
    return {
        "periodicity": float(np.clip(periodicity, 0, 1)),
        "vowel_share": band(250, 1200) / max(band(80, 10000), 1e-12),
        "tilt": float(10 * np.log10((band(4000, 10000) + 1e-10) / (band(250, 4000) + 1e-10))),
    }


def context(pcm, start, tokens, index, mapping):
    center = round(start * 24000)
    if not 0 <= index < len(tokens) or center < 960 or center + 960 > len(pcm):
        raise ValueError("Missing complete context or token")
    return {
        "before": section(pcm[center - 960 : center]),
        "after": section(pcm[center : center + 960]),
        "previous": "start" if not index else edge(mapping, tokens[index - 1], -1),
        "initial": edge(mapping, tokens[index], 0),
    }


def index_by(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def checked_audio(root, file, pin):
    path = (root / file).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Escaping audio path")
    return pcm16(path, pin)


def extract_provider(inputs, mapping, diagnostic):
    source = inputs["corpus"]
    root = Path(source["path"]).parent
    takes = index_by(read_rows(root, "takes.jsonl", source["sha256"]), "id")
    labels = read_rows(root, "words.jsonl", source["sha256"])
    paired = inputs["paired"]
    archive = Path(paired["path"]).parent
    pairs = read_rows(archive, "paired.jsonl", paired["sha256"])
    if (
        digest(archive / "paired.jsonl") != diagnostic["paired_sha256"]
        or digest(root / "words.jsonl") != diagnostic["words_sha256"]
    ):
        raise ValueError("Incorrect training pair archive")
    grouped = {}
    for r in labels:
        grouped.setdefault(r["id"], []).append(r)
    entries, raw, scripts = [], {}, {}
    for key, row in takes.items():
        if row["split"] != "train" or not row["synthetic"]:
            raise ValueError("Unexpected provider split")
        tokens = words(row["text"])
        if scripts.setdefault("train-" + row["family"], tuple(tokens)) != tuple(tokens):
            raise ValueError("Conflicting scripts within a family")
        pcm = checked_audio(root, row["file"], row["sha256"])
        for index, (token, label) in enumerate(zip(tokens, grouped.pop(key), strict=True)):
            if label["word"] != token or label["index"] != index or label["family"] != row["family"]:
                raise ValueError("Word order or family changed")
            if not label["training_weight"]:
                continue
            if label["excluded"] or not row["lexical_exact_both"] or label["alignment"] is None:
                raise ValueError("Excluded word received training weight")
            loc = context(pcm, label["alignment"]["ctc"]["start_s"], tokens, index, mapping)
            entries.append({"id": key, "sha256": row["sha256"], "index": index, "word": token, "context": loc})
            raw[key, index] = label
    if grouped:
        raise ValueError("Missing provider take")
    expected = {(r["pair"], r["position"]): r for r in diagnostic["observations"]}
    rows = []
    for pair in pairs:
        native = pair["native"]
        key = pair["provider"]["id"]
        if pair["split"] != "train" or pair["provider"]["sha256"] != takes[key]["sha256"]:
            raise ValueError("Changed matched take")
        tokens = words(takes[key]["text"])
        pcm = checked_audio(archive, native["file"], native["sha256"])
        for item in pair["words"]:
            if not item["lexical_eligible"]:
                continue
            i = item["index"]
            row = expected.pop((pair["id"], i))
            if (
                item["provider_span"] != raw[key, i]["alignment"]
                or row["word"] != tokens[i]
                or row["family"] != pair["family"]
            ):
                raise ValueError("Pair and word clocks disagree")
            loc = context(pcm, item["native_span"]["ctc"]["start_s"], tokens, i, mapping)
            rows.append({**row, "context": loc, "id": key, "native_sha256": native["sha256"]})
    if expected or len(rows) != len(diagnostic["observations"]):
        raise ValueError("Incomplete diagnostic comparison")
    return entries, rows, scripts


def admitted(text, ctc, asr):
    if ctc["hash"] != asr["waveform_sha256"] or abs(ctc["seconds"] - asr["audio_seconds"]) > 1 / 24000:
        raise ValueError("Recognition clocks belong to different audio")
    if asr["word_edits"] or not words(ctc["decoded"]) == words(text) == words(asr["transcript"]):
        return None
    return supported_words(text, ctc, {**asr, "duration_s": asr["audio_seconds"]})


def from_clock(inputs, role, entry):
    root = Path(inputs[role + "_ctc"]["path"]).parents[1] / "audio"
    filename = Path(entry["file"])
    if filename.parent != Path("audio"):
        raise ValueError("Unexpected clock path")
    pcm = checked_audio(root, filename.name, entry["hash"])
    return pcm, local_band_power(pcm)


def measurement(item, span):
    pcm, bands = item
    start = span["ctc"]["start_s"]
    attack = measure(pcm, start, min(span["whisper"][1], len(pcm) / 24000), *bands)
    if attack is None:
        raise ValueError("Missing acoustic observation")
    return summary(attack, envelope(pcm, start))


def human_pairs(inputs, mapping, excluded):
    def read(name):
        source = inputs[name]
        return read_pinned(Path(source["path"]), source["sha256"])

    plan = read("plan")
    human = index_by(read("human_ctc")["rows"], "parent")
    native = index_by(read("native_ctc")["rows"], "parent")
    n_asr = index_by([r for r in read("native_whisper")["rows"] if r["role"] == "ordinary"], "id")
    h_asr = index_by(read("human_whisper")["rows"], "parent")
    seen = set()
    counts = Counter()
    output = []
    for family, reference in plan["references"].items():
        text = reference["text"]
        tokens = words(text)
        takes = {}
        for pair in reference["contrast_rows"]:
            if pair["split"] != "train":
                raise ValueError("Unexpected training membership")
            for value in ("neutral", "directed"):
                key = pair[value]
                if human[key]["speaker"] != pair["speaker_id"]:
                    raise ValueError("Different reference voice")
                takes[key] = human[key]["label"]
        if tuple(tokens) in seen:
            raise ValueError("Repeating human script")
        seen.add(tuple(tokens))
        if tuple(tokens) in excluded:
            counts["overlap"] += len(takes)
            continue
        spans = admitted(text, native[family], n_asr[family])
        if spans:
            original = from_clock(inputs, "native", native[family])
        for key, style in takes.items():
            if key not in h_asr:
                counts["no_whisper"] += 1
                continue
            if not spans:
                counts["native_unmatched"] += 1
                continue
            timing = admitted(text, human[key], h_asr[key])
            if not timing:
                counts["human_unmatched"] += 1
                continue
            shared = sorted(spans.keys() & timing.keys() - {0})
            if not shared:
                counts["no_shared_internal"] += 1
                continue
            target = from_clock(inputs, "human", human[key])
            counts["used"] += 1
            for i in shared:
                loc = context(original[0], spans[i]["ctc"]["start_s"], tokens, i, mapping)
                output.append(
                    {
                        "pair": key,
                        "position": i,
                        "style": style,
                        "family": family,
                        "word": tokens[i],
                        "context": loc,
                        "native": measurement(original, spans[i]),
                        "reference": measurement(target, timing[i])["high_delta_db"],
                    }
                )
    if sum(counts.values()) != len(human) or not output:
        raise ValueError("Unaccounted human recordings")
    return output, dict(counts)


def exclusions(held, scripts):
    # This manifest is the union of the replay panel and the synthetic training panel.
    rows = {key: tuple(words(MARKUP.sub("", text))) for key, _, text in held}
    if len(rows) != len(held) or not scripts or any(rows.get(key) != text for key, text in scripts.items()):
        raise ValueError("Unverified synthetic exclusion")
    replay = {text for key, text in rows.items() if key not in scripts}
    if not replay or replay.intersection(scripts.values()):
        raise ValueError("Evaluation script overlaps provider text")
    return set(rows.values()), len(rows) - len(scripts)


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    files = read_pinned(args.inputs, plan["inputs_sha256"])
    for spec in files.values():
        if digest(Path(spec["path"])) != spec["sha256"]:
            raise ValueError("Changed acoustic source")
    if (plan["context_ms"], plan["minimum_span_ms"]) != (40, 40):
        raise ValueError("Changed observation window")
    mapping = dictionary(Path(files["lexicon"]["path"]))
    diagnostic = json.loads(Path(files["diagnostic"]["path"]).read_text())
    entries, pairs, scripts = extract_provider(files, mapping, diagnostic)
    ref = plan["reference"]
    if len(entries) != ref["supervised"] or len(pairs) != ref["pairs"]:
        raise ValueError("Changed comparison denominator")
    print(f"1/3 {len(entries)} unique training words and {len(pairs)} paired contexts", flush=True)
    held = json.loads(Path(files["exclude"]["path"]).read_text())
    blocked, replay_count = exclusions(held, scripts)
    print(
        f"2/3 excluding {replay_count} replay cases and {len(scripts)} provider scripts from human training",
        flush=True,
    )
    human, counts = human_pairs(files, mapping, blocked)
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": "Training context only. Lexicon-based phone categories and periodicity are proxies.",
            "recordings": counts,
            "provider": entries,
            "diagnostic": pairs,
            "human": human,
        },
    )
    print(
        f"3/3 {len(human)} paired human internal words across {len({r['family'] for r in human})} scripts",
        flush=True,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("inputs", "plan", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
