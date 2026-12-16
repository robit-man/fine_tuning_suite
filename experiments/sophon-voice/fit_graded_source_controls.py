"""Fit graded pitch and source-noise controls to the measured native waveform response."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


GRADES = ("light", "strong")
BOUNDS = np.asarray([3., 4.])
PROBES = {"stock": (0., 0.), "pitch-down": (-1.5, 0.), "pitch-up": (1.5, 0.),
          "noise-down": (0., -3.), "noise-up": (0., 3.)}
SCALE = np.asarray([3., 6.])


def harmonic_contrast(mel, action):
    """Adjust local spectral contrast inside the voiced harmonic band."""
    import torch
    from torch.nn import functional as F

    from fit_laugh_coupled_pitch import mel_centers

    bands = mel_centers(mel.shape[1])
    weight = np.minimum(np.clip((bands - 120.) / 220., 0., 1.), np.clip((4100. - bands) / 1800., 0., 1.))
    weight = torch.as_tensor(weight, device=mel.device, dtype=mel.dtype)[None, :, None]
    smooth = F.avg_pool1d(F.pad(mel.transpose(1, 2), (3, 3), mode="replicate"), 7, stride=1).transpose(1, 2)
    delta = torch.tanh((mel - smooth) / .35) * weight
    gain = torch.as_tensor(action, device=mel.device, dtype=mel.dtype) * (np.log(10.) / 20.)
    return mel + delta * gain


def actuate(engine, hift, mel, batches, amount, policy):
    from fit_laugh_coupled_pitch import shift_detail
    from fit_word_laugh_spectrum import feature_grid
    from native_hift_excitation import render, smooth_frames

    if np.shape(amount) != (2,) or not np.isfinite(amount).all() or (np.abs(amount) > BOUNDS).any():
        raise ValueError("Use a finite bounded pitch and noise command")
    frames = mel[0].float().cpu().numpy()
    _, activity = feature_grid(frames, policy["activity_floor"])
    commands = smooth_frames(activity[:, None] * amount)
    harmonics = shift_detail(mel, commands[:, 0], policy)
    if policy.get("harmonic_contrast") and commands[:, 1].any():
        contrast = commands[:, 1].copy()
        harmonics = harmonic_contrast(harmonics, contrast)
        # In the coupled route, positive commands sharpen harmonic detail and
        # reduce the native voiced noise that competes with it.
        commands[:, 1] = -3. * contrast
    return render(engine, hift, harmonics, batches, commands, strength=float(np.any(commands)))


def fitting_cases(args, parent):
    from fit_graded_residual_gain import fitting_inputs
    from training_suite.training.sophon_voice.data import transcript_digest

    fitting_registration = read_pinned(args.fitting_registration, parent["registration_sha256"])
    rows, identity = fitting_inputs(args, fitting_registration)
    cases = [(path, row["id"], row["style"], native, mel, targets)
             for path, row, native, mel, targets in rows]
    expansion = read_pinned(args.endpoints, args.endpoints_sha256)
    if expansion["active_fit_sha256"] != args.registration_sha256:
        raise ValueError("New endpoints must be disjoint from this exact graded registration")
    archive = args.provider / "native-training-anchors"
    measured = read_pinned(archive / "mels/summary.json", expansion["mels_sha256"])
    source = read_pinned(archive / "capture/source.json", measured["capture_source_sha256"])
    native = read_pinned(archive / "capture/summary.json", measured["capture_summary_sha256"])
    if any(source[field] != identity[field] for field in ("voice_sha256", "audit_sha256", "upstream_commit", "weight_storage")):
        raise ValueError("Strong endpoints came from a different original renderer")
    by_id = {row["id"]: row for row in native["rows"]}
    mel_by_id = {row["id"]: row for row in measured["rows"]}
    extra = defaultdict(list)
    ungraded = {transcript_digest(case[3]["tagged_text"]) for case in cases}
    for row in expansion["rows"]:
        anchor = by_id[row["native_id"]]
        mel = mel_by_id[row["native_id"]]
        if (transcript_digest(row["text"]) in ungraded or not anchor["native_replay_exact"]
                or anchor["tagged_text"] != row["text"] or row["style"] not in parent["styles"]
                or anchor["waveform_sha256"] != row["native_sha256"]
                or anchor["latent_sha256"] != row["native_latent_sha256"] or mel["mel_sha256"] != row["mel_sha256"]):
            raise ValueError("A recovered target crossed splits or refers to different native audio")
        for mark in row["targets"]:
            extra[row["native_id"], row["style"], mark["index"]].append(mark)
    grouped = defaultdict(list)
    for (identifier, style, index), marks in extra.items():
        anchor = marks[0]["native"]
        if any(mark["native"] != anchor for mark in marks):
            raise ValueError("The new speakers must share one independently timed native word")
        strong = np.median([[mark["pitch_st"], mark["periodicity_db"]] for mark in marks], axis=0)
        grouped[identifier, style].append({"index": index, "native": anchor, "targets": [None, strong.tolist()]})
    cases.extend((archive, f"{identifier}-{style}-strong-endpoint", style, by_id[identifier], mel_by_id[identifier], marks)
                 for (identifier, style), marks in grouped.items())
    return cases, identity


def calibrate(args):
    import torch

    from audit_voiced_grain import inventory
    from capture_native_word_mels import load_audited_engine
    from fit_laugh_excitation import load_mel, measurements
    from training_suite.training.sophon_voice.data import transcript_digest
    from training_suite.training.sophon_voice.latent_targets import _wav

    parent = read_pinned(args.registration, args.registration_sha256)
    motion = read_pinned(args.pitch_policy, args.pitch_policy_sha256)
    original = read_pinned(args.activity, args.activity_sha256)
    policy = {key: motion[key] for key in ("maximum_mel_shift_db", "low_frequency_flat_hz", "low_frequency_cutoff_hz")}
    policy["activity_floor"] = original["activity_floor"]
    probes = PROBES
    if args.couple_harmonicity:
        policy["harmonic_contrast"] = True
        probes = {key.replace("noise", "contrast"): value for key, value in PROBES.items()}
    stock_arm, pitch_down, pitch_up, source_down, source_up = probes
    cases, identity = fitting_cases(args, parent)
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "cases": len(cases)})
    rows, waveforms, cached = [], [], {}
    for number, (root, identifier, style, native, observed, targets) in enumerate(cases, 1):
        checksum = native["waveform_sha256"]
        if checksum not in cached:
            mel = torch.from_numpy(load_mel(root, observed)).cuda()[None]
            files = {}
            for arm, amount in probes.items():
                pcm, _ = actuate(engine, core.hift, mel, observed["vocoder_batches"], np.asarray(amount), policy)
                path = args.out / f"probe-{len(cached) + 1:02d}-{arm}.wav"
                _wav(path, pcm)
                file_sha = digest(path)
                if len(pcm) != 2 * native["replay_samples"] or (arm == "stock" and file_sha != checksum):
                    raise ValueError(f"The source probe changed the original waveform geometry for {identifier}")
                files[arm] = inventory(path, file_sha)
                waveforms.append({"file": path.name, "stock_sha256": checksum, "sha256": file_sha, "arm": arm})
            cached[checksum] = files
        labels = [{"index": mark["index"], "intervals": {"native-directed": mark["native"]}} for mark in targets]
        values = {arm: measurements(data, labels) for arm, data in cached[checksum].items()}
        for mark in targets:
            index = mark["index"]
            if not all(index in observed_values for observed_values in values.values()):
                continue
            stock = values[stock_arm][index]
            # Measure each direction separately. The physical response can be asymmetric.
            slopes = np.asarray([[values[arm][index] - stock for arm in (pitch_down, source_down)],
                                 [values[arm][index] - stock for arm in (pitch_up, source_up)]])
            slopes /= np.asarray([[[-1.5], [-3.]], [[1.5], [3.]]])
            wanted = [None if target is None else target[:2] for target in mark["targets"]]
            rows.append({"id": identifier, "family": transcript_digest(native["tagged_text"]), "style": style,
                         "index": index, "target": wanted, "slopes": slopes.tolist(), "stock_sha256": checksum})
        print(f"probe {number}/{len(cases)} {identifier} words={len(rows)}", flush=True)
    if not rows:
        raise ValueError("No original words kept common acoustic support across the physical probes")
    write_json(args.out / "response.json", {"scope": "Emitted response on fitting-only original stock frames",
                                            "policy": policy, "controls": probes, "responses": rows,
                                            "waves": waveforms, "training_cases": len(cases),
                                            "voice_sha256": identity["voice_sha256"], "audit_sha256": identity["audit_sha256"],
                                            "registration_sha256": args.registration_sha256,
                                            "endpoints_sha256": args.endpoints_sha256})


def experiment_response(slopes, command):
    """Interpolate the measured signed response in physical semitones and dB."""
    slope = np.where((command[None, :, None] >= 0), slopes[:, 1], slopes[:, 0])
    return np.einsum("nac,a->nc", slope, command)


def solve(rows):
    from scipy.optimize import least_squares

    slopes = np.asarray([row["slopes"] for row in rows])
    target = np.asarray([[item if item is not None else [np.nan, np.nan] for item in row["target"]] for row in rows])
    valid = np.isfinite(target).all(axis=2)
    counts = Counter(row["family"] for row in rows)
    weight = np.sqrt([1. / (counts[row["family"]] * len(counts)) for row in rows])
    direction = np.nan_to_num(target[:, 1] / SCALE)
    energy = np.square(direction).sum(axis=1)
    complete = valid.all(axis=1) & (energy > 1e-6)

    def residual(parameters):
        commands = parameters.reshape(2, 2)
        values = np.stack([experiment_response(slopes, command) for command in commands], axis=1) / SCALE
        mismatch = (values - target / SCALE) * weight[:, None, None]
        projected = (values * direction[:, None, :]).sum(axis=2) / np.maximum(energy[:, None], 1e-6)
        steps = np.column_stack((projected[:, 0], projected[:, 1] - projected[:, 0]))
        ordinal = (.08 - steps).clip(min=0) * weight[:, None]
        return np.r_[mismatch[valid].ravel(), .5 * ordinal[complete].ravel(), .25 * parameters / np.tile(BOUNDS, 2)]

    limit = np.tile(BOUNDS, 2)
    starts = [(0., 0.), (.35, .35), (-.35, .35), (.35, -.35), (-.35, -.35)]
    candidates = [least_squares(residual, (p / 2, n / 2, p, n), bounds=(-limit, limit), loss="soft_l1")
                  for p, n in starts]
    found = min(candidates, key=lambda item: item.cost)
    zero = np.square(residual(np.zeros(4)))
    zero_cost = (np.sqrt(1. + zero) - 1.).sum()
    return found.x.reshape(2, 2).tolist(), float(found.cost), float(zero_cost)


def fit(args):
    source = read_pinned(args.response, args.response_sha256)
    registration = read_pinned(args.registration, source["registration_sha256"])
    by_style = defaultdict(list)
    for row in source["responses"]:
        by_style[row["style"]].append(row)
    fitting, commands = {}, {}
    for style in registration["styles"]:
        if style not in by_style:
            raise ValueError(f"Missing fitting response for {style}")
        rows = by_style[style]
        values, cost, baseline = solve(rows)
        commands[style] = dict(zip(GRADES, values, strict=True))
        fitting[style] = {"words": len(rows), "scripts": len({row["family"] for row in rows}),
                          "objective": cost, "zero_objective": baseline}
    write_json(args.out, {"scope": "Measured native pitch and voiced source-noise response with original speech frames fixed",
                          "response_sha256": args.response_sha256, "endpoints_sha256": source["endpoints_sha256"],
                          "original_registration_sha256": registration["original_registration_sha256"],
                          "additional_registration_sha256": registration["additional_registration_sha256"],
                          "voice_sha256": source["voice_sha256"], "audit_sha256": source["audit_sha256"],
                          "policy": source["policy"], "commands": commands, "fitting": fitting})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for callback, files, values in (
        (calibrate, ("original", "supplement", "registration", "fitting-registration", "endpoints", "provider", "pitch-policy", "activity",
                     "audit", "model", "upstream", "out"),
         ("registration-sha256", "endpoints-sha256", "pitch-policy-sha256", "activity-sha256", "gpu")),
        (fit, ("response", "registration", "out"), ("response-sha256",)),
    ):
        parser = modes.add_parser(callback.__name__)
        for name in files:
            parser.add_argument(f"--{name}", type=Path, required=True)
        for name in values:
            parser.add_argument(f"--{name}", required=True)
        if callback is calibrate:
            parser.add_argument("--memory-mib", type=int, required=True)
            parser.add_argument("--couple-harmonicity", action="store_true")
        parser.set_defaults(run=callback)
    args = cli.parse_args()
    args.run(args)
