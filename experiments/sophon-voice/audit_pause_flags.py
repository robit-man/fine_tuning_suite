"""Check protected frames against frozen phone emissions without changing either word clock."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_pause_context import evidence
from label_transition_context import index_by
from safetensors.numpy import load_file


def covered(n, spans):
    starts = np.arange(n) * 480
    mask = np.zeros(n, bool)
    for span in spans:
        a, b = [round(span[k] * 24000) for k in ("start_s", "end_s")]
        mask |= (starts < b) & (starts + 480 > a)
    return mask


def phones(posterior, spec, n):
    times = (np.arange(len(posterior)) * spec["input_stride"] + (spec["input_receptive_field"] - 1) / 2) / spec[
        "input_rate"
    ]
    values = 1 - posterior[:, spec["blank_id"]].astype(float)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Invalid posterior")
    distance = np.abs(times[None, :] - (np.arange(n)[:, None] + 0.5) * 0.02)
    if (distance.min(1) > 0.04).any():
        raise ValueError("Incomplete time coverage")
    return np.where(distance <= 0.04, values[None, :], 0).max(1)


def run(args):
    root = args.source
    audit = read_pinned(args.events / "audit.json", args.audit_sha256)
    prior = read_pinned(root / "support-ordered/fit.json", audit["fit_sha256"])
    plan = read_pinned(root / "support-ordered-plan.json", prior["plan_sha256"])
    inputs = read_pinned(root / "plan.json", plan["source_plan"])["sets"]["train"]
    base = Path(inputs["path"])
    spec = read_pinned(args.phones, args.phones_sha256)
    if any(spec["input_sha256"][k] != v for k, v in inputs["pins"].items()):
        raise ValueError("Phone and word sources differ")
    archive = index_by(spec["rows"], "case")
    word = {
        name: index_by(read_pinned(base / name / "summary.json", inputs["pins"][name])["rows"], "parent")
        for name in ("ctc", "whisper")
    }
    path = args.events / "diagnostic.npz"
    if digest(path) != audit["data_sha256"]:
        raise ValueError("Changed event scores")
    with np.load(path, allow_pickle=False) as f:
        x = dict(f)
    peaks = []
    ctc = []
    whisper = []
    for i, row in enumerate(evidence(plan, "train")):
        key = row["id"]
        n = row["frames"]
        mark = x["key"] == key
        file = args.phones.parent / (key + ".safetensors")
        info = archive[key]
        if (
            mark.sum() != n
            or not np.array_equal(x["position"][mark], np.arange(n))
            or info["cohort"] != "primary"
            or digest(file) != info["posterior_sha256"]
            or any(
                s != row["waveform_sha256"]
                for s in (info["pcm_sha256"], word["ctc"][key]["hash"], word["whisper"][key]["waveform_sha256"])
            )
        ):
            raise ValueError("Different training input")
        post = load_file(file)["posterior"]
        if post.shape != (info["frames"], len(spec["vocabulary"])):
            raise ValueError("Changed phone inventory")
        peaks.append(phones(post, spec, n))
        ctc.append(covered(n, word["ctc"][key]["word_spans"]))
        whisper.append(covered(n, word["whisper"][key]["words"]))
        print(f"{i + 1}/64 {key}", flush=True)
    peak, ctc, whisper = map(np.concatenate, (peaks, ctc, whisper))
    if not np.array_equal(x["speech"], ctc | whisper):
        raise ValueError("Speech union mismatch")
    flags = {}
    for name, row in prior["arms"].items():
        pred = x[name + "_score"] > row["threshold"]

        def summarize(group, pred=pred):
            return {
                "total": int(group.sum()),
                "emission": int((group & (peak >= 0.5)).sum()),
                "selected": int((group & pred).sum()),
                "selected_emission": int((group & pred & (peak >= 0.5)).sum()),
            }

        flags[name] = {
            key: summarize(mask)
            for key, mask in (
                ("both", ctc & whisper),
                ("whisper", whisper & ~ctc),
                ("ctc", ctc & ~whisper),
                ("target", x["target"]),
                ("gap", x["gap"]),
            )
        }
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "source_sha256": args.audit_sha256,
            "phones_sha256": args.phones_sha256,
            "arms": flags,
            "scope": "Maximum nonblank probability at least 0.5 within 40 ms. A blank does not prove silence.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("source", "events", "phones", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("audit", "phones"):
        cli.add_argument("--" + name + "-sha256", required=True)
    run(cli.parse_args())
