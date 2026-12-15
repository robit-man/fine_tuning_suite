"""Use unpaired training speech to estimate how abrupt a word release can be."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, words, write_json
from torch.nn import functional as F

from training_suite.sophon_speech import MARKUP


def attack_contrast(audio):
    """High-band log-amplitude prominence on both sides, in nepers, at 2 ms intervals."""
    # Floor relative to broadband power so turning speech down cannot lower the loss.
    window = torch.hann_window(192, device=audio.device, dtype=audio.dtype)
    spectrum = torch.stft(audio, 192, 48, window=window, center=False, return_complex=True)
    high = (spectrum[:, 32:81].abs() / window.sum()).square().sum(1)
    floor = audio.square().mean(-1, keepdim=True).clamp_min(1e-12) * 0.0016
    envelope = 0.5 * (high + floor).log()
    # Compare the centre with the louder shoulder, averaging 8–16 ms on each side.
    # Ordinary rising or falling edges have one sustained side and low contrast.
    context = F.avg_pool1d(envelope[:, None], 5, 1).squeeze(1)
    return (envelope[:, 8:-8] - torch.maximum(context[:, :-12], context[:, 12:])).relu()


def isolated_attack_loss(prediction, teacher, limit):
    """Protect corresponding releases in the frozen teacher within 6 ms of their centre."""
    allowed = F.max_pool1d(teacher[:, None], 7, 1, 3).squeeze(1).clamp_min(limit)
    extra = (prediction - allowed).relu()
    # Include sparse peaks at any time. No E2 clock, probe position or transcript enters this term.
    return extra.square().topk(max(1, extra.shape[-1] // 50), dim=-1).values.mean()


def script_id(text):
    return sha256(" ".join(words(MARKUP.sub("", text))).encode()).hexdigest()


def calibrate(root, rows, excluded):
    by_voice = {}
    records = []
    seen_id, seen_audio = set(), set()
    for row in rows:
        path = (root / row["file"]).resolve(strict=True)
        key = row["id"]
        if (
            not path.is_relative_to(root.resolve())
            or row["split"] != "train"
            or row["synthetic"] is not True
            or row["language"] != "en"
            or key in seen_id
            or row["sha256"] in seen_audio
            or script_id(row["text"]) in excluded
        ):
            raise ValueError("Expected disjoint, unique synthetic training examples")
        seen_id.add(key)
        seen_audio.add(row["sha256"])
        pcm = pcm16(path, row["sha256"])
        if len(pcm) != row["samples"] or not pcm.any():
            raise ValueError("Missing or silent recording")
        agreed = all(row["word_edits"][name] == 0 for name in ("ctc", "whisper"))
        if row["lexical_exact_both"] != agreed:
            raise ValueError("Conflicting word evidence")
        item = {"id": key, "speaker": row["speaker"], "sha256": row["sha256"], "exact": agreed, "onsets": []}
        records.append(item)
        if not agreed:
            continue
        trace = attack_contrast(torch.from_numpy(pcm).float()[None])[0]
        # 4 ms to the STFT centre and 16 ms trimmed for the two-sided comparison.
        time = 0.020 + 0.002 * torch.arange(len(trace), dtype=torch.float64)
        for word in row["onset_labels"]:
            if not word["aligned_by_both"] or word["acoustic"] is None:
                continue
            start = word["ctc_start_s"]
            end = min(start + 0.075, word["whisper_span_s"][1])
            region = trace[(time >= start - 0.030) & (time < end)]
            if len(region) and end > start:
                peak = float(region.max())
                by_voice.setdefault(row["speaker"], []).append(peak)
                item["onsets"].append({"index": word["word_index"], "peak": peak})
    if len(by_voice) < 2 or min(map(len, by_voice.values())) < 5:
        raise ValueError("Need at least five supported targets per voice and two distinct voices")
    summary = {
        name: {"onsets": len(peaks), "q90": float(torch.tensor(peaks).quantile(0.9))}
        for name, peaks in by_voice.items()
    }
    return {
        "rows": records,
        "by_voice": summary,
        "limit": sum(v["q90"] for v in summary.values()) / len(summary),
        "takes_used": sum(bool(row["onsets"]) for row in records),
        "targets_used": sum(len(r["onsets"]) for r in records),
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("labels", "panel", "scheduled"):
        cli.add_argument("--" + name, type=Path, required=True)
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    labels = read_pinned(args.labels, args.labels_sha256)
    panel = read_pinned(args.panel, args.panel_sha256)
    scheduled = read_pinned(args.scheduled, args.scheduled_sha256)
    excluded = {r["script_sha256"] for r in panel["rows"]}
    excluded.update(script_id(r["text"]) for r in scheduled["rows"] if r["language"] == "en")
    result = calibrate(args.labels.parent, labels["rows"], excluded)
    result.update(
        labels_sha256=args.labels_sha256,
        panel_sha256=args.panel_sha256,
        scheduled_sha256=args.scheduled_sha256,
        method="Equal-weight mean of per-voice 90th percentiles of high-band log-amplitude contrast at supported word starts. Training use only.",
    )
    write_json(args.out, result)
