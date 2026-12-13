"""Fit a frame-level phone readout from frozen Talker latents and native PCM."""

from argparse import ArgumentParser
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.numpy import load_file as load_probabilities
from safetensors.numpy import save_file
from safetensors.torch import load_file as load_frames
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from score_contextual_shared_eval import pinned
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F

FLOOR = 1e-7


def emissions(native, observation, lattice):
    frames = native["frames"].float().numpy()
    codes, remainder = divmod(observation["replay_samples"], 960)
    slots = np.arange(4 * len(frames))
    slots = slots[slots % 26 != 25][:codes]
    if remainder or len(slots) != codes or frames.shape != tuple(observation["latent_shape"]) or not np.isfinite(frames).all():
        raise ValueError(f"The native emission clock changed for {observation['id']}")
    width = len(lattice["vocabulary"])
    probs = lattice["posterior"]
    if (probs.ndim != 2 or len(probs) == 0 or probs.shape[1] != width or not np.isfinite(probs).all()
            or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-4)):
        raise ValueError("The frozen phone teacher needs normalized posteriors")
    centers = (np.arange(len(probs)) * lattice["stride"] + (lattice["field"] - 1) / 2) / lattice["rate"]
    if abs(centers[-1] - codes * .04) > .1:
        raise ValueError("The phone lattice and native code clock differ in duration")
    bounds = np.searchsorted(centers, np.arange(codes + 1) * .04)
    targets = np.stack([probs[lo:hi].mean(axis=0) if hi > lo else probs[min(lo, len(probs) - 1)]
                        for lo, hi in pairwise(bounds)])
    values = frames[slots // 4]
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), FLOOR)
    phase = np.eye(4, dtype=np.float32)[slots % 4]
    return np.column_stack((values, phase)), targets


def read_cohort(clock, native, plan_path):
    plan = pinned(plan_path, plan_path.with_suffix(".sha256"))
    capture = read_pinned(native / "summary.json", plan["native_summary_sha256"])
    evidence = pinned(clock / "phones/lattices.json", clock / "acoustic-capture.sha256")
    registration = clock / "registration.json"
    clips = pinned(registration, clock / "acoustic-capture.sha256")
    if evidence["registration_sha256"] != digest(registration) or evidence["teacher_sha256"] != clips["teacher"]["sha256"]:
        raise ValueError("Native phone targets and the reviewed waveform registration differ")
    vocabulary = {key: evidence[key] for key in ("teacher_sha256", "vocabulary", "blank", "rate", "stride", "field")}
    anchors = {row["id"]: row for row in capture["rows"]}
    heard = {row["case"]: row for row in evidence["rows"]}
    if len(heard) != len(evidence["rows"]) or heard.keys() != {row["id"] for row in plan["rows"]}:
        raise ValueError("Use every planned speech sequence, including cases with unverified focus pronunciation")
    rows = []
    for row in plan["rows"]:
        key = row["id"]
        anchor, measured = anchors[key], heard[key]
        frames, posterior = native / f"{key}.safetensors", clock / "phones" / f"{key}.safetensors"
        if (not anchor["native_replay_exact"] or row["source_pcm_sha256"] != anchor["waveform_sha256"]
                or measured["waveform_sha256"] != anchor["waveform_sha256"] or digest(frames) != anchor["latent_sha256"]
                or digest(posterior) != measured["posterior_sha256"]):
            raise ValueError(f"Native frames or observed phone targets changed for {key}")
        encoded, targets = emissions(load_frames(frames), anchor, {**vocabulary, **load_probabilities(posterior)})
        rows.append((key, row["focus"], encoded, targets))
    return rows, vocabulary, {"plan_sha256": digest(plan_path), "posterior_manifest_sha256": digest(clock / "phones/lattices.json"),
                              "recordings": len(rows)}


def without_blank(values, blank):
    labels = np.delete(values, blank, axis=1)
    mass = labels.sum(axis=1, keepdims=True)
    return labels / np.maximum(mass, FLOOR), mass[:, 0]


def fit_conditional(reduced, targets, blank, loss_kind):
    labels, mass = without_blank(targets, blank)
    center = reduced.mean(axis=0)
    scale = np.maximum(reduced.std(axis=0), FLOOR)
    data = torch.from_numpy((reduced - center) / scale)
    head = nn.Linear(data.shape[1], labels.shape[1])
    if loss_kind != "entropy":
        fit = Ridge(alpha=1).fit(data.numpy(), labels, sample_weight=mass)
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(fit.coef_))
            head.bias.copy_(torch.from_numpy(fit.intercept_))
        temperature = 1.
        if loss_kind == "calibrated-squared-error":
            fitted = fit.predict(data.numpy())
            target_logits = (labels * fitted).sum(axis=1)

            def cross_entropy(log_temperature):
                temperature = np.exp(log_temperature)
                losses = logsumexp(fitted / temperature, axis=1) - target_logits / temperature
                return np.average(losses, weights=mass)

            calibrated = minimize_scalar(cross_entropy, bounds=(np.log(.003), 0), method="bounded")
            if not calibrated.success:
                raise RuntimeError("The training-only phone calibration did not converge")
            temperature = float(np.exp(calibrated.x))
        return center, scale, head, temperature
    labels = torch.from_numpy(labels)
    mass = torch.from_numpy(mass)
    torch.manual_seed(17)
    head.reset_parameters()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.015)
    for _ in range(12):
        for batch in torch.randperm(len(data)).split(512):
            loss = -(labels[batch] * F.log_softmax(head(data[batch]), dim=-1)).sum(dim=1)
            loss = (loss * mass[batch]).sum() / mass[batch].sum().clamp(min=FLOOR)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return center, scale, head, 1.


def conditional_metrics(reduced, targets, held, expected, blank, loss_kind):
    center, scale, head, temperature = fit_conditional(reduced, targets, blank, loss_kind)
    train_phones, train_mass = without_blank(targets, blank)
    phones, mass = without_blank(expected, blank)
    prior = np.maximum(np.average(train_phones, weights=train_mass, axis=0), FLOOR)
    prior /= prior.sum()
    with torch.no_grad():
        logits = head(torch.from_numpy((held - center) / scale))
        if loss_kind == "squared-error":
            logits = F.softplus(logits / .03).log()
        log_prob = F.log_softmax(logits / temperature, dim=-1).numpy()
    active = expected.argmax(axis=1) != blank
    return {"phone_head_cross_entropy": float(np.average(-(phones * log_prob).sum(axis=1), weights=mass)),
            "conditional_prior_cross_entropy": float(np.average(-(phones * np.log(prior)).sum(axis=1), weights=mass)),
            "phone_head_matches": int(((logits.argmax(dim=1).numpy() == phones.argmax(axis=1)) & active).sum()),
            "fitting_temperature": temperature}


def measure(train, targets, held, expected, blank, conditional_loss):
    pca = PCA(n_components=64, svd_solver="randomized", random_state=0)
    reduced = pca.fit_transform(train)
    held_features = pca.transform(held)
    fit = Ridge(alpha=1).fit(reduced, targets)
    values = np.maximum(fit.predict(held_features), FLOOR)
    guess = values / values.sum(axis=1, keepdims=True)
    prior = np.maximum(targets.mean(axis=0), FLOOR)
    prior /= prior.sum()
    nonblank = expected.argmax(axis=1) != blank
    exact = guess.argmax(axis=1) == expected.argmax(axis=1)
    preferred = guess.copy()
    preferred[:, blank] = -1
    conditional = preferred.argmax(axis=1) == expected.argmax(axis=1)
    result = {"positions": len(held), "nonblank_teacher_positions": int(nonblank.sum()),
            "student_cross_entropy": float(-(expected * np.log(guess)).sum(axis=1).mean()),
            "prior_cross_entropy": float(-(expected * np.log(prior)).sum(axis=1).mean()),
            "student_top_phone_matches": int(exact.sum()), "nonblank_top_phone_matches": int((exact & nonblank).sum()),
            "conditional_phone_matches": int((conditional & nonblank).sum())}
    if conditional_loss:
        result.update(conditional_metrics(reduced, targets, held_features, expected, blank, conditional_loss))
    return result


def run(args):
    rows, sources, vocabularies = [], [], []
    for clock, native, plan in args.cohort:
        examples, vocabulary, source = read_cohort(clock.resolve(), native.resolve(), plan.resolve())
        rows.extend(examples)
        vocabularies.append(vocabulary)
        sources.append(source)
    families = sorted({row[1] for row in rows})
    if len(families) < 3 or len({row[0] for row in rows}) != len(rows) or any(v != vocabularies[0] for v in vocabularies):
        raise ValueError("Phone readout fitting requires disjoint training clips and one shared phone teacher")
    data = np.concatenate([row[2] for row in rows])
    targets = np.concatenate([row[3] for row in rows])
    groups = np.concatenate([np.repeat(row[1], len(row[2])) for row in rows])
    results = {}
    blank = int(vocabularies[0]["blank"])
    for family in families:
        test = groups == family
        results[family] = measure(data[~test], targets[~test], data[test], targets[test], blank,
                                  args.conditional_loss if args.weights else None)
        print(f"{len(results)}/{len(families)} {family} held-family phone readout scored", flush=True)
    checkpoint = None
    if args.weights:
        improved_prior = all(row["phone_head_cross_entropy"] < row["conditional_prior_cross_entropy"] for row in results.values())
        improved_matches = sum(row["phone_head_matches"] for row in results.values()) > sum(
            row["conditional_phone_matches"] for row in results.values())
        if improved_prior and improved_matches:
            pca = PCA(n_components=64, svd_solver="randomized", random_state=0)
            center, scale, head, temperature = fit_conditional(pca.fit_transform(data), targets, blank, args.conditional_loss)
            save_file({"pca_mean": pca.mean_, "pca_axes": pca.components_, "feature_center": center, "feature_scale": scale,
                       "weight": head.weight.detach().numpy(), "bias": head.bias.detach().numpy(),
                       "temperature": np.array([temperature], dtype=np.float32)}, str(args.weights),
                      metadata={"blank_id": str(blank), "teacher_sha256": vocabularies[0]["teacher_sha256"],
                                "conditional_loss": args.conditional_loss, "training_script_sha256": digest(Path(__file__)),
                                "scope": "Training-only conditional phone loss on native frame and code phase"})
            checkpoint = {"sha256": digest(args.weights), "blank_id": blank, "teacher_vocabulary": vocabularies[0]["vocabulary"]}
    write_json(args.out, {"scope": "Training-only whole-utterance phone teacher readout on frozen native acoustic frames",
                          "recordings": len(rows), "positions": len(data), "sources": sources,
                          "teacher_sha256": vocabularies[0]["teacher_sha256"], "folds": results, "conditional_checkpoint": checkpoint,
                          "conditional_loss": args.conditional_loss if args.weights else None})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs=3, type=Path, action="append", required=True, metavar=("CLOCK", "NATIVE", "PLAN"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="fit and seal a qualified differentiable conditional readout")
    parser.add_argument("--conditional-loss", choices=("entropy", "squared-error", "calibrated-squared-error"), default="entropy")
    run(parser.parse_args())
