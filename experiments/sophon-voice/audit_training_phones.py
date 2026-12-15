"""Measure independent phone support at both ends of the native training recordings."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from align_attack_phones import evidence
from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import checked_audio, index_by
from score_paired_mel import encoder


def band_levels(frames):
    """Rectangular RMS and normalized Hann band levels on the original 20 ms grid."""
    if frames.ndim != 2 or frames.shape[1] != 480 or not np.isfinite(frames).all():
        raise ValueError("Incomplete or nonfinite training frames")
    window = np.hanning(480)
    power = (
        2 * abs(np.fft.rfft(frames * window, axis=1)) ** 2 / (480 * (window**2).sum())
    )

    def db(x):
        return 10 * np.log10(np.maximum(x, 1e-12))

    return {
        "total": db((frames**2).mean(1)),
        "bass": db(power[:, 1:4].sum(1)),
        "speech": db(power[:, 4:80].sum(1)),
        "high": db(power[:, 80:200].sum(1)),
    }


def sound(x, anchor):
    if anchor is None or anchor < 240 or anchor + 240 > len(x):
        return None
    levels = band_levels(x[anchor - 240 : anchor + 240][None])
    return {k: float(v[0]) for k, v in levels.items()}


def trailing(x, end):
    if end is None:
        return None
    start = round(end["last_end_s"] * 24000) + 6000
    tail = x[start:]
    grid = tail[: len(tail) // 480 * 480].reshape(-1, 480)
    levels = band_levels(grid)
    active = levels["total"] > -50
    if not np.array_equal(np.flatnonzero(active), end["active_frames"]):
        raise ValueError("Post-speech active frames changed")
    return {
        "observed": len(active),
        "active": int(active.sum()),
        "bass_above_speech": int((active & (levels["bass"] > levels["speech"])).sum()),
        "high_above_minus50": int((active & (levels["high"] > -50)).sum()),
    }


def first(r, root, align):
    data = {k: r[k] for k in ("id", "used_path", "text")}
    anchor = None
    for key in ("stock", "joint"):
        x = checked_audio(root, r["id"] + "-" + key + ".wav", r[key])
        labels, status = align(x, r["text"])
        phone = labels[0]["phones"][0] if labels else None
        if key == "stock":
            anchor = phone["sample_24k"] if phone else None
            original = x
        elif len(x) != len(original) or not np.array_equal(x[12000:], original[12000:]):
            raise ValueError("Later speech changed")
        data[key] = dict(
            status=status,
            phone=phone,
            center=sound(x, anchor),
            before=sound(x, anchor - 480) if anchor is not None else None,
            after=sound(x, anchor + 480) if anchor is not None else None,
            sha256=r[key],
        )
    if data["stock"]["phone"] and data["joint"]["phone"]:
        if data["stock"]["phone"]["symbol"] != data["joint"]["phone"]["symbol"]:
            raise ValueError("Changed dictionary symbol")
    return data


def training(rows):
    return index_by([r for r in rows if r["split"] == "train"], "id")


def endings(p, align):
    root = Path(p["pairs"])
    pairs = training(read_pinned(root / "pairs.json", p["pairs_sha256"])["rows"])
    clocks = read_pinned(root / "results.json", p["clocks_sha256"])
    if clocks["pairs_sha256"] != p["pairs_sha256"]:
        raise ValueError("Changed final word sources")
    times = training(clocks["rows"])
    fits = {
        key: index_by(read_pinned(Path(path), pin)["train"]["rows"], "id")
        for key, (path, pin) in p["fits"].items()
    }
    if len(pairs) != 93 or any(
        d.keys() != pairs.keys() for d in [times, *fits.values()]
    ):
        raise ValueError("Different training pairs")
    for key, case in pairs.items():
        t = times[key]
        if (
            case["text"] != t["text"]
            or t["speaker"] != case["speaker"]
            or any(
                f[key]["word_end_s"] != t["prior"]["word_end_s"] for f in fits.values()
            )
        ):
            raise ValueError("Different training clocks")
        data = dict(
            id=key,
            speaker=case["speaker"],
            decisions={k: f[key]["exit_ready_s"] for k, f in fits.items()},
        )
        for k in ("native", "human"):
            rec = case[k]["ctc"]
            if case[k]["id"] != f"{key}-{k}" or Path(key).name != key:
                raise ValueError("Changed recording identifier")
            x = checked_audio(root, f"audio/{key}-{k}.wav", rec["hash"])
            labels, status = align(x, case["text"])
            phone = labels[-1]["phones"][-1] if labels else None
            anchor = phone["sample_24k"] if phone else None
            data[k] = dict(
                sha256=rec["hash"],
                phone=phone,
                status=status,
                word_end_s=t[k]["last_end_s"] if t[k] else None,
                center=sound(x, anchor),
                tail=trailing(x, t[k]),
            )
        yield data


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    p = read_pinned(args.plan, args.plan_sha256)
    align = encoder(*evidence(Path(p["reference"]), p["capture_sha256"]))
    if p["mode"] == "start":
        src = Path(p["render"])
        render = read_pinned(src / "renders.json", p["renders_sha256"])
        if (
            render["plan_sha256"] != p["input_plan"]
            or len(index_by(render["rows"], "id")) != 160
        ):
            raise ValueError("Changed training replay")
        count = 160
        items = (first(r, src, align) for r in render["rows"])
    elif p["mode"] == "end":
        count = 93
        items = endings(p, align)
    else:
        raise ValueError("Invalid audit mode")
    rows = []
    for r in items:
        rows.append(r)
        print(f"{len(rows)}/{count} {r['id']}", flush=True)
    write_json(
        args.out,
        dict(
            rows=rows,
            plan_sha256=args.plan_sha256,
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
