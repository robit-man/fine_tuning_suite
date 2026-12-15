"""Prepare independent phone supervision on auxiliary training recordings, avoiding embedded scripts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import align_attack_phones as alignment
import fit_attack_selector as detector
import numpy as np
from align_native_pause_phones import pronunciation_dictionary
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_pause_context import energy, read_clip
from build_attack_targets import guards
from label_transition_context import index_by
from safetensors.numpy import load_file


def overlaps(tokens, blocked):
    if not tokens or not blocked:
        raise ValueError("Empty input or exclusion set")

    def includes(sequence, sub):
        return any(sequence[i : i + len(sub)] == sub for i in range(len(sequence) - len(sub) + 1))

    return any(includes(tokens, item) or includes(item, tokens) for item in blocked)


def features(clip, row, tokenizer):
    ends = clip["windows"][:, 1]
    x = detector.acoustics(clip["mel"], ends)
    for i, n in enumerate(ends):
        if not np.array_equal(x[:n], detector.acoustics(clip["mel"][:, :n], ends[: i + 1])):
            raise ValueError("Later context is visible")
    return np.column_stack((x, detector.text_inputs(row, tokenizer, len(x))))


def run(args):
    root = args.root
    plan = read_pinned(root / "extra-plan.json", args.plan_sha256)
    prior = read_pinned(root / "fit/fit.json", plan["prior"])
    base = read_pinned(root / "fit-plan.json", prior["plan_sha256"])
    if prior["code_sha256"] != digest(Path(detector.__file__)):
        raise ValueError("Changed input features")
    tokenizer = detector.cursor.tokenizer_for(base)
    result = read_pinned(root / "targets.json", base["targets"])
    target_plan = read_pinned(root / "target-plan.json", result["plan_sha256"])
    native = read_pinned(root / "native/summary.json", target_plan["native"])
    native_plan = read_pinned(root / "native-plan.json", native["plan_sha256"])
    audit = read_pinned(root / "audit.json", native_plan["phone_audit"])
    aligned = read_pinned(root / "aligned.json", audit["aligned_sha256"])
    phone_plan, source = alignment.evidence(root, aligned["capture_sha256"])
    blocked = {tuple(words(r["text"])) for r in source["rows"]}
    path = Path(phone_plan["dictionary"])
    if digest(path) != phone_plan["dictionary_sha256"]:
        raise ValueError("Changed dictionary")
    dictionary = pronunciation_dictionary(path)
    folder = Path(plan["context"])
    incoming = read_pinned(folder / "capture/summary.json", plan["context_capture"])
    inputs = read_pinned(folder / "plan.json", plan["context_plan"])["sets"]["train"]
    scripts = index_by(
        read_pinned(Path(inputs["path"]) / "stock/summary.json", inputs["pins"]["stock"])["rows"], "id"
    )
    lattice = Path(plan["phones"])
    data = read_pinned(lattice, plan["phones_sha256"])
    samples = index_by([r for r in data["rows"] if r["cohort"] == "primary"], "case")
    records = index_by([r for r in incoming["records"] if r["split"] == "train"], "id")
    if (
        incoming["plan_sha256"] != plan["context_plan"]
        or len(scripts) != 64
        or samples.keys() != records.keys()
        or samples.keys() != scripts.keys()
        or data["teacher_sha256"] != phone_plan["model_sha256"]
        or any(data["input_sha256"][k] != v for k, v in inputs["pins"].items())
        or any(
            data["input_" + k] != source[src]
            for k, src in (("rate", "rate"), ("stride", "stride"), ("receptive_field", "field"))
        )
        or {s: int(k) for k, s in data["vocabulary"].items()} != source["vocabulary"]
    ):
        raise ValueError("Auxiliary training package changed")
    args.out.mkdir(mode=0o700)
    examples = []
    omitted = {}
    counts = Counter()
    seen = set()
    for j, (key, row) in enumerate(scripts.items(), 1):
        tokens = tuple(words(row["tagged_text"]))
        if tokens in seen:
            raise ValueError("Duplicate auxiliary script")
        seen.add(tokens)
        if overlaps(tokens, blocked):
            omitted[key] = "embedded_script"
            continue
        item, record = samples[key], records[key]
        file = lattice.parent / (key + ".safetensors")
        if (
            item["pcm_sha256"] != row["waveform_sha256"]
            or record["waveform_sha256"] != item["pcm_sha256"]
            or digest(file) != item["posterior_sha256"]
        ):
            raise ValueError("Audio and phone mismatch")
        clip, raw = read_clip(folder / "capture", record)
        labels, status = alignment.align(tokens, load_file(file)["posterior"], dictionary, source)
        if status != "aligned":
            omitted[key] = status
            continue
        n = len(raw) // 480
        guard, uncertain = guards(
            n, {"status": status, "words": labels}, target_plan["posterior"], target_plan["protection_frames"]
        )
        quiet = energy(raw)["speech_band"] < target_plan["quiet_dbfs"]
        consonant = np.zeros(n, bool)
        vowel = np.zeros(n, bool)
        for word in labels[1:]:
            first = word["phones"][0]
            if first["posterior"] >= target_plan["posterior"]:
                mask = vowel if first["category"] == "vowel" else consonant
                mask[first["sample_24k"] // 480] = True
        protected = guard | uncertain | quiet | consonant
        positive = vowel & ~protected
        x = features(clip, row, tokenizer)
        path = args.out / (key + ".npz")
        np.savez_compressed(path, x=x, guard=protected, positive=positive)
        examples.append({"id": key, "pin": digest(path), "frames": n, "positives": int(positive.sum())})
        counts.update(
            {
                "frames": n,
                "vowels": int(vowel.sum()),
                "positives": int(positive.sum()),
                "protected": int(protected.sum()),
            }
        )
        print(f"{j}/64 {key}", flush=True)
    write_json(
        args.out / "summary.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "records": examples,
            "omitted": omitted,
            "counts": dict(counts),
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
