"""Fit a compact addressee model on labeled speech, before the reply is generated."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from time import monotonic


ALIASES = ("Phosphor", "Aster", "Cyra", "Dahlia", "Orbit", "Pico", "Sol", "Terra")
PEOPLE = ("Abby", "Avery", "Devin", "Elena", "Greg", "Kai", "Leila", "Marta",
          "Nadia", "Priya", "Reese", "Samir", "Sasha", "Tessa", "Theo", "Vivian")
EVENTS = {"T": 1, "N4_Q": 1, "N1": 0, "N2": 0, "N3": 0, "N4_R": 0}
SPLITS = ("train", "calibration", "held")

# Matched supervision varies the speaker's intent while preserving the words
# inside the quotation. Keep the request forms themselves disjoint by split.
READING_REQUESTS = {
    "train": (
        "Read this line out loud: {words}", "Could you repeat the following? {words}",
        "I'd like to hear you say {words}", "Can you give me a reading of this? {words}",
        "Speak this sentence for me. {words}", "Recite this passage: {words}",
        "Let me hear how you pronounce this. {words}", "Please quote the line {words}",
    ),
    "calibration": (
        "Would you read this back to me? {words}", "I need you to recite the words {words}",
        "Say this phrase aloud for me. {words}", "Please give me a spoken version of {words}",
    ),
    "held": (
        "Could you say the next sentence verbatim? {words}", "Repeat after me. {words}",
        "I'd like you to voice these words. {words}", "Read the following exactly as written. {words}",
    ),
}


def prepare_quotation(source, out):
    """Use the frozen address partitions as sources, without introducing incident audio."""
    inventory = read(source / "inventory.json")
    manifest = {}
    groups = set()
    for split in SPLITS:
        path = source / f"{split}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != inventory[split]["sha256"]:
            raise ValueError(f"Changed source partition {split}")
        originals = [json.loads(line) for line in path.open()]
        current_groups = {row["group"] for row in originals}
        if current_groups & groups:
            raise ValueError("A scene crossed quotation partitions")
        groups.update(current_groups)
        rows = []
        used = set()
        for row in originals:
            # Only the existing reviewed reading curriculum supplies literal
            # positives. A normal request to perform work belongs to the other class.
            reading = row["source"] == "admitted-spoken-dialogue-curriculum" and row["event"] == "reading"
            rows.append({**row, "label": int(reading)})
            if row["source"] != "duplex-mpe" or row["event"] != "T":
                continue
            words = row["speech"].strip()
            key = " ".join(words.casefold().split())
            if not 3 <= len(key.split()) <= 20 or key in used:
                continue
            used.add(key)
            index = number(row["id"])
            forms = READING_REQUESTS[split]
            request = forms[index % len(forms)].format(words=words)
            recipient = PEOPLE[index % len(PEOPLE)]
            assistant = row["assistant"]
            direct = request if index % 2 else f"{assistant}, {request}"
            for mode, label, speech in (
                ("literal", 1, direct),
                ("other_person", 0, f"{recipient}, {request}"),
                ("reported", 0, f"She handed him the page and asked, {request}"),
                ("mention", 0, f"They were practicing the line {words}"),
            ):
                rows.append({**row, "id": f"{row['id']}/{mode}", "label": label, "mode": mode,
                             "event": mode, "speech": speech, "source": "paired-quotation"})
        target = out / f"{split}.jsonl"
        with target.open("x") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        manifest[split] = {"rows": len(rows), "scenes": len(current_groups),
                           "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                           "labels": dict(Counter(row["label"] for row in rows)),
                           "modes": dict(Counter(row["mode"] for row in rows))}
    write(out / "inventory.json", manifest)
    print(json.dumps(manifest), flush=True)


def number(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def partition(group):
    bucket = number("public-address-context-v1/" + group) % 100
    return "train" if bucket < 72 else "calibration" if bucket < 86 else "held"


def prepare(source, action_panels, speech_panels, out, vocative_pairs=False):
    """Keep explicit/implicit scene pairs and duplicate speech in one partition."""
    partitions = {split: [] for split in SPLITS}
    paired = {}
    for mode in ("implicit", "explicit"):
        for scene in read(source / "manifests" / f"{mode}.json"):
            paired.setdefault(scene["pair_id"], []).append(scene)
    if not paired or any(len(pair) != 2 for pair in paired.values()):
        raise ValueError("Every scene must have two addressing variants")

    # Hold the entire recording together when a scripted fragment recurs
    # across multiple scene pairs, regardless of its address label.
    owner = {}
    parent = {key: key for key in paired}

    def representative(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for key, scenes in sorted(paired.items()):
        for scene in scenes:
            for turn in scene["turns"]:
                earlier = owner.setdefault(turn["audio_path"], key)
                first, second = sorted((representative(earlier), representative(key)))
                parent[second] = first

    for key, scenes in sorted(paired.items()):
        split = partition(representative(key))
        alias = ALIASES[number(key) % len(ALIASES)]
        for scene in scenes:
            turns = scene["turns"]
            for idx, turn in enumerate(turns):
                case = f"{scene['scenario_id']}/{turn['turn_index']}"
                event = turn["event_type"]
                label = EVENTS[event]
                if split == "train" and not label and event == "N2" and number(case) % 3:
                    continue
                excerpts = () if number(case) % 4 == 0 else turns[max(0, idx - 3):idx]
                context = [re.sub(r"\bAria\b", alias, t["text"], flags=re.IGNORECASE) for t in excerpts]
                current = re.sub(r"\bAria\b", alias, turn["text"], flags=re.IGNORECASE)
                partitions[split].append({
                    "id": case, "group": representative(key), "source": "duplex-mpe",
                    "mode": scene["addressing"], "event": event, "label": label,
                    "assistant": alias, "context": context, "speech": current,
                })

    used_words = set()
    for panel in action_panels:
        for row in read(panel):
            if row["split"] != "train":
                continue
            for column in ("action", "non_action"):
                speech = row[column]
                identity = " ".join(speech.casefold().split())
                if identity in used_words:
                    continue
                used_words.add(identity)
                partitions["train"].append({
                    "id": f"{panel.stem}/{row['group']}/{column}", "group": row["group"],
                    "source": "authored-device-dialogue", "mode": "direct", "event": "direct", "label": 1,
                    "assistant": ALIASES[number(identity) % len(ALIASES)], "context": [], "speech": speech,
                })
                if not vocative_pairs:
                    continue
                # Keep what is being asked fixed while varying who is asked.
                # Vary position and punctuation to reflect recognized speech.
                for variation in range(12):
                    seed = number(f"{identity}/{variation}")
                    assistant = ALIASES[seed % len(ALIASES)]
                    other = PEOPLE[(seed // len(ALIASES)) % len(PEOPLE)]
                    patterns = ("{name}, {speech}", "{name} {speech}", "Hey {name}, {speech}",
                                "{speech} {name}?")
                    format_speech = patterns[variation % len(patterns)]
                    for label, name in ((0, other), (1, assistant)):
                        frame = format_speech.format(name=name, speech=speech)
                        partitions["train"].append({
                            "id": f"{panel.stem}/{row['group']}/{column}/{variation}/{label}",
                            "group": row["group"], "source": "paired-device-address",
                            "mode": "direct", "event": "vocative", "label": label,
                            "assistant": assistant, "context": [], "speech": frame,
                        })

    for panel in speech_panels:
        for row in read(panel)["rows"]:
            if row["partition"] != "fit":
                continue
            speech = row["request"]
            identity = " ".join(speech.casefold().split())
            if not identity or identity in used_words:
                continue
            used_words.add(identity)
            # The delivery and natural reply corpora supply addressed speech
            # requests beyond information queries and computer actions.
            for offset in range(4):
                alias = ALIASES[(number(identity) + offset) % len(ALIASES)]
                partitions["train"].append({
                    "id": f"{panel.parent.name}/{row['id']}/{offset}", "group": row["family"],
                    "source": "admitted-spoken-dialogue-curriculum", "mode": "direct", "event": row["mode"], "label": 1,
                    "assistant": alias, "context": [], "speech": speech,
                })

    manifest = {}
    for split, rows in partitions.items():
        if len({record["label"] for record in rows}) != 2:
            raise ValueError(f"Both outcomes are required in {split}")
        path = out / f"{split}.jsonl"
        with path.open("x") as target:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=target)
        manifest[split] = {
            "scenes": len({row["group"] for row in rows}), "rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "labels": dict(Counter(row["label"] for row in rows)), "modes": dict(Counter(row["mode"] for row in rows)),
        }
    write(out / "inventory.json", manifest)
    print(json.dumps(manifest), flush=True)


def fit(dataset, checkpoint, out, epochs, batch_size, allocator_mib, *, quotation=False):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from torch.nn.functional import cross_entropy
    from training_suite.sophon_addressee import model_input

    torch.manual_seed(404)
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    total_memory = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_mib * 2**20 / total_memory), device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True, num_labels=2).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)
    started = monotonic()

    def load(split):
        path = dataset / f"{split}.jsonl"
        return [json.loads(line) for line in path.open()]

    def batch(rows):
        context, speech = zip(*(model_input(row["assistant"], row["context"], row["speech"]) for row in rows))
        encoded = tokenizer(list(context), list(speech), padding=True, truncation=True, max_length=160, return_tensors="pt")
        return {key: values.to(device) for key, values in encoded.items()}

    @torch.inference_mode()
    def predict(rows, phase, epoch):
        model.eval()
        probabilities = []
        for start in range(0, len(rows), batch_size):
            logits = model(**batch(rows[start:start + batch_size])).logits.float()
            probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
            print(json.dumps({"phase": phase, "epoch": epoch, "done": len(probabilities),
                              "total": len(rows)}), flush=True)
        return np.asarray(probabilities)

    def stats(rows, scores, threshold):
        outcome = {}
        for name in ("all", "implicit", "explicit", "N1", "N2", "N3", "N4_R", "T", "N4_Q",
                     "literal", "other_person", "reported", "mention"):
            selected = [i for i, row in enumerate(rows) if name in ("all", row["mode"], row["event"])]
            subsets = {}
            for label in (0, 1):
                group = [index for index in selected if rows[index]["label"] == label]
                if group:
                    subsets["quiet" if label == 0 else "addressed"] = {
                        "count": len(group),
                        "released": int((scores[group] >= threshold).sum()),
                    }
            if subsets:
                outcome[name] = subsets
        return outcome

    def calibrate(rows, scores, maximum_false_acceptance):
        if quotation:
            # The original address threshold tolerates some false positives.
            # A literal quote authorizes public speech, so select on zero false
            # releases across every calibration negative, including commands.
            quiet = [score for row, score in zip(rows, scores, strict=True) if not row["label"]]
            return float(np.nextafter(max(quiet), 1.0))
        thresholds = []
        for event in ("N1", "N2", "N3", "N4_R"):
            quiet = sorted(scores[i] for i, row in enumerate(rows) if row["event"] == event)
            errors = int(len(quiet) * maximum_false_acceptance)
            thresholds.append(float(np.nextafter(quiet[len(quiet) - errors - 1], 1.0)))
        return max(thresholds)

    train, calibration = (load(name) for name in ("train", "calibration"))
    counts = Counter(row["label"] for row in train)
    weights = torch.tensor([len(train) / (2 * counts[index]) for index in (0, 1)], device=device)
    epoch_rows = []
    best = -1
    steps_per_epoch = (len(train) + batch_size - 1) // batch_size
    for epoch in range(1, epochs + 1):
        model.train()
        ordering = list(range(len(train)))
        random.Random(404 + epoch).shuffle(ordering)
        for start in range(0, len(train), batch_size):
            window = [train[idx] for idx in ordering[start:start + batch_size]]
            target = torch.tensor([row["label"] for row in window], device=device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**batch(window)).logits
                loss = cross_entropy(logits, target, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            print(json.dumps({"phase": "fit", "epoch": epoch,
                              "done": (epoch - 1) * steps_per_epoch + start // batch_size + 1,
                              "total": epochs * steps_per_epoch,
                              "loss": round(loss.item(), 5), "elapsed_s": round(monotonic() - started, 2)}), flush=True)
        scores = predict(calibration, "validation", epoch)
        threshold = calibrate(calibration, scores, 0.025)
        receipt = {"epoch": epoch, "threshold": threshold, "confusion": stats(calibration, scores, threshold)}
        epoch_rows.append(receipt)
        addressed = receipt["confusion"]["all"]["addressed"]["released"]
        print(json.dumps({"phase": "calibration", **receipt}), flush=True)
        if addressed > best:
            best = addressed
            model.save_pretrained(out / "selected")
            tokenizer.save_pretrained(out / "selected")
            selection = receipt
    model = AutoModelForSequenceClassification.from_pretrained(out / "selected", local_files_only=True).to(device)
    held = load("held")
    held_scores = predict(held, "held_validation", selection["epoch"])
    with (out / "held-evaluation.jsonl").open("x") as trace:
        for row, score in zip(held, held_scores, strict=True):
            print(json.dumps({k: row[k] for k in ("id", "event", "group", "mode", "label")} | {"score": score}), file=trace)
    result = {"scope": "literal quotation" if quotation else "transcript and causal speech context",
              "elapsed_s": monotonic() - started,
              "peak_bytes": torch.cuda.max_memory_reserved(), "selected": selection,
              "calibration_epochs": epoch_rows, "held": stats(held, held_scores, selection["threshold"]),
              "unthresholded_held": stats(held, held_scores, 0.5)}
    write(out / "result.json", result)
    print(json.dumps({"phase": "held", "held": result["held"], "elapsed_s": result["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--action-panel", type=Path, action="append", default=[])
    prep.add_argument("--speech-panel", type=Path, action="append", default=[])
    prep.add_argument("--vocative-pairs", action="store_true")
    prep.add_argument("--out", type=Path, required=True)
    quote = commands.add_parser("prepare-quotation")
    quote.add_argument("--source", type=Path, required=True)
    quote.add_argument("--out", type=Path, required=True)
    train = commands.add_parser("fit")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--allocator-mib", type=int, default=10000)
    train.add_argument("--quotation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    if args.command == "prepare":
        prepare(args.source, args.action_panel, args.speech_panel, args.out, args.vocative_pairs)
    elif args.command == "prepare-quotation":
        prepare_quotation(args.source, args.out)
    else:
        fit(args.dataset, args.checkpoint, args.out, args.epochs, args.batch_size, args.allocator_mib,
            quotation=args.quotation)
