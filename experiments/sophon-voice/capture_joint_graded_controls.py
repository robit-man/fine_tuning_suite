"""Replay pitch and harmonic contrast together around the emitted strength settings."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_graded_source_controls import ACCENT_BOUNDS, BOUNDS, GRADES


FACTORS = (.65, 1., 1.35)
GRID = dict(zip((f"pitch{left}-contrast{right}" for left, right in product(range(3), repeat=2)),
                product(FACTORS, repeat=2), strict=True))
CENTER = "pitch1-contrast1"


def scale_controls(command, factors):
    """Keep both the global and local contribution within the native bounds."""
    baseline = np.asarray(command)
    bounds = np.r_[BOUNDS, ACCENT_BOUNDS]
    if baseline.shape != bounds.shape or (np.abs(baseline) > bounds).any() or not np.isfinite(baseline).all():
        raise ValueError("Expected one bounded native pitch/contrast command per global and local control")
    return np.clip(baseline * np.tile(factors, 2), -bounds, bounds)


def capture(args):
    import torch

    from capture_native_word_mels import load_audited_engine
    from fit_graded_residual_gain import fitting_inputs
    from fit_graded_source_controls import actuate
    from fit_laugh_excitation import load_mel
    from score_graded_native_delivery import provider_targets
    from training_suite.training.sophon_voice.latent_targets import _wav

    registration = read_pinned(args.registration, args.registration_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    prior = read_pinned(args.prior / "registration.json", args.prior_sha256)
    prior_capture = read_pinned(args.prior / "summary.json", prior["capture_sha256"])
    if prior["flexible_sha256"] != args.fit_sha256:
        raise ValueError("The command center must match the archived flexible PCM")
    training, identity = fitting_inputs(args, registration)
    if any(fit[key] != identity[key] for key in ("voice_sha256", "audit_sha256")):
        raise ValueError("Use the same original Talker, conditioning voice and decoder")
    candidates = {row[1]["id"]: row for row in training if row[1]["split"] == "train"}
    archived = {row["id"]: row for row in prior_capture["rows"]}
    cases = prior["rows"]
    if len({row["id"] for row in cases}) != len(cases) or not cases:
        raise ValueError("The joint probe requires a unique frozen fitting cohort")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"cases": len(cases), "grid": GRID, "gpu": args.gpu})
    rows = []
    reused, rendered = 0, 0
    for index, case in enumerate(cases, 1):
        key = case["id"]
        root, row, native, cached_mel, _ = candidates[key]
        targets = {str(i): value.tolist() for i, value in provider_targets(row).items()}
        if any(case[field] != row[field] for field in ("style", "text", "text_sha256")) or targets != case["targets"]:
            raise ValueError(f"Archived fitting registration changed for {key}")
        observed = load_mel(root, cached_mel)
        mel = torch.from_numpy(observed).cuda()[None]
        batches = cached_mel["vocoder_batches"]
        takes = {}
        joins = None
        original = archived[f"{key}-stock"]
        if original["waveform_sha256"] != native["waveform_sha256"]:
            raise ValueError(f"Archived stock PCM changed for {key}")

        def reuse(source_id, filename):
            src = args.prior / f"{source_id}.wav"
            old = archived[source_id]
            pin = old["waveform_sha256"]
            if digest(src) != pin or not old["replay_samples"] == native["replay_samples"]:
                raise ValueError(f"Archived PCM or sample count changed for {source_id}")
            if old["tagged_text"] != case["text"]:
                raise ValueError(f"Archived center text changed for {source_id}")
            (args.out / filename).hardlink_to(src)
            return {"file": filename, "sha256": pin, "archived_id": source_id}

        takes["stock"] = reuse(f"{key}-stock", f"{key}-stock.wav")
        reused += 1
        for grade in GRADES:
            command = fit["commands"][case["style"]][grade]
            center_name = f"{key}-{grade}-{CENTER}.wav"
            takes[grade] = {CENTER: reuse(f"{key}-flexible-{grade}", center_name)}
            seen = {tuple(command): takes[grade][CENTER]}
            reused += 1
            for name, factors in GRID.items():
                if name == CENTER:
                    continue
                filename = f"{key}-{grade}-{name}.wav"
                used = scale_controls(command, factors)
                if tuple(used) in seen:
                    source = seen[tuple(used)]
                    (args.out / filename).hardlink_to(args.out / source["file"])
                    takes[grade][name] = dict(source, file=filename)
                    reused += 1
                    continue
                wave, offsets = actuate(engine, core.hift, mel, batches, used, fit["policy"])
                if (wave, offsets) != actuate(engine, core.hift, mel, batches, used, fit["policy"]):
                    raise ValueError(f"Native PCM failed exact replay for {filename}")
                if len(wave) != 2 * native["replay_samples"] or (joins is not None and offsets != joins):
                    raise ValueError(f"Joint controls changed the native PCM clock for {filename}")
                joins = offsets
                dest = args.out / filename
                _wav(dest, wave)
                take = {"file": filename, "sha256": digest(dest), "command": used.tolist()}
                takes[grade][name] = seen[tuple(used)] = take
                rendered += 1
        if joins is None:
            raise ValueError(f"No changed control exercised the native output clock for {key}")
        rows.append({**case, "replay_samples": native["replay_samples"], "vocoder_joins": joins, "takes": takes})
        print(f"replay {index}/{len(cases)} {key} rendered={rendered} reused={reused}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Native joint response at two emitted fitting strengths",
                                          "prior_sha256": args.prior_sha256, "fit_sha256": args.fit_sha256,
                                          "grid": GRID, "rendered": rendered, "reused": reused, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "supplement", "registration", "fit", "prior", "audit", "model", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("registration", "fit", "prior"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    capture(parser.parse_args())
