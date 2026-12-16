"""Learn shared Talker corrections from measured code rescues and graded acoustic targets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_graded_native_delivery import objective, prepare
from fit_laugh_text_trajectory import predicted_frames
from fit_talker_code_targets import emit
from probe_graded_codec_residual import components


NOMINAL_GRADES = (("low", 0., 1.), ("medium", .5, 1.), ("high", 1., 1.))


class LexicalCondition(nn.Module):
    """Apply a bounded shared correction with a trainable offset per direction."""

    def __init__(self, parent, rank=8, bound=.025):
        super().__init__()
        self.register_buffer("parent", parent)
        self.encode = nn.Linear(parent.shape[-1], rank, bias=False)
        self.decode = nn.Linear(rank, parent.shape[-1], bias=False)
        self.direction = nn.Parameter(torch.zeros(len(parent), rank, device=parent.device))
        self.bound = bound
        nn.init.zeros_(self.encode.weight)
        self.to(parent.device)

    def forward(self, index, blend, amplitude):
        light, strong = self.parent[index]
        base = torch.lerp(light, strong, blend)
        coefficients = self.encode(F.layer_norm(base, base.shape)) + self.direction[index]
        correction = self.decode(coefficients).tanh()
        return amplitude * (base + self.bound * correction)


@dataclass
class GeneratedExample:
    key: str
    style: str
    setting: tuple
    frames: torch.Tensor
    memory: torch.Tensor
    voice: torch.Tensor | None
    clock: dict
    reference: tuple
    code_logits: torch.Tensor
    detail: torch.Tensor
    labels: torch.Tensor | None
    rejected_codes: torch.Tensor | None
    windows: list
    residual_windows: list


def capture_assets(root, capture_sha):
    raw = read_pinned(root / "capture/summary.json", capture_sha)
    return {row["id"]: row for row in raw["rows"]}


def verify_native_path(root, take):
    path = root / "capture" / f"{take['id']}.safetensors"
    if digest(path) != take["latent_sha256"]:
        raise ValueError(f"Changed original native frames for {take['id']}")
    return path


def cond_with_voice(condition, voice):
    return condition if voice is None else condition + voice


def native_codes(engine, take, windows):
    codes = []
    for (start, _, first, stop), (full, _, _) in zip(take["native_adapter_plans"], windows, strict=True):
        local = slice(4 * (first - start), 4 * (stop - start))
        keep = engine.keep65(4 * first, 4 * (stop - first))[::2]
        codes.append(full[0, local][keep])
    return torch.cat(codes)[:take["replay_samples"] // 960]


def contributing_code_mask(engine, projection, window, device):
    start, stop, first, last = window
    slots = torch.arange(4 * (stop - start), device=device)
    emitted = slots[4 * (first - start):4 * (last - start)]
    emitted = emitted[engine.keep65(4 * first, 4 * (last - first))[::2]]
    offsets = slots[None, :] - emitted[:, None]
    history = projection.conv2.kernel_size[0] - 1
    return ((offsets >= -history) & (offsets <= projection.pre_lookahead_len)).any(dim=0)


@torch.no_grad()
def generated_example(args, engine, core, controls, styles, plan, previous, source, item, repair):
    arm = item["condition"]
    script, style = item["script"], item["style"]
    take = source[f"{script}-{arm}"]
    if repair:
        recorded_pin, wave_pin = item["bad_latent_sha256"], item["bad_pcm_sha256"]
    else:
        recorded_pin, wave_pin = item["latent_sha256"], item["waveform_sha256"]
    if (take["latent_sha256"] != recorded_pin or take["waveform_sha256"] != wave_pin
            or not take["native_replay_exact"]):
        raise ValueError("The recorded generated rehearsal differs from its registered source")
    original = previous[script]
    blend, level = plan["arms"][arm]["strong_fraction"], plan["arms"][arm]["amplitude"]
    style_index = styles.index(style)
    base = torch.lerp(*controls.parent[style_index], blend) * level
    donor = None
    if repair:
        donor = source[f"{script}-{item['retained_condition']}"]
        if (donor["waveform_sha256"] != item["retained_pcm_sha256"]
                or donor["latent_sha256"] != item["retained_latent_sha256"]):
            raise ValueError("The retained donor differs from the registered source")
    return recorded_example(
        engine, core, args.response / "capture-train", take, original, verify_native_path(args.parent, original),
        base, style, (blend, level), donor=donor,
        expected_code_changes=item["different_hard_codes"] if repair else None,
    )


@torch.no_grad()
def recorded_example(engine, core, capture, take, original, original_path, base, style, setting, *,
                     donor=None, expected_code_changes=None, component="code"):
    clock = take["text_alignment"]
    if any(clock[key] != original["text_alignment"][key] for key in
           ("token_ids", "register", "text_context_length")):
        raise ValueError(f"Generated text memory changed for {take['id']}")
    memory = load_file(original_path, device="cuda")
    latents = capture / f"{take['id']}.safetensors"
    if digest(latents) != take["latent_sha256"] or not take["native_replay_exact"]:
        raise ValueError("Generated frame source changed")
    frames = load_file(latents, device="cuda")["frames"]
    voice = memory.get("text_condition")
    ref = predicted_frames(engine, core, frames, memory["text_memory"], clock, cond_with_voice(base, voice),
                           training=False)
    native = take["replay_samples"] // 960
    logits, _, detail = emit(core.m2, frames, native)
    labels, rejected = None, None
    windows = []
    residual_windows = []
    if donor is not None:
        if (not donor["native_replay_exact"] or any(take[key] != donor[key] for key in
                ("text_alignment", "native_adapter_plans", "native_decoder_batches", "replay_samples"))):
            raise ValueError("A component donor must share the exact original clock")
        donor_path = capture / f"{donor['id']}.safetensors"
        if digest(donor_path) != donor["latent_sha256"]:
            raise ValueError("Retained code donor frame source changed")
        donor_frames = load_file(donor_path, device="cuda")["frames"]
        schedule = take["native_adapter_plans"]
        clean = components(core.m2, donor_frames, schedule)
        failed = components(core.m2, frames, schedule)
        preferred_codes = native_codes(engine, donor, clean)
        original_codes = native_codes(engine, take, failed)
        if len(preferred_codes) != len(logits) or int((preferred_codes != original_codes).sum()) != expected_code_changes:
            raise ValueError("Exact native code differences disagree with the registered diagnostic")
        if component == "code":
            labels, rejected = preferred_codes, original_codes
            for window, positive, negative in zip(schedule, clean, failed, strict=True):
                preferred, wrong = positive[0][0], negative[0][0]
                altered = contributing_code_mask(engine, core.m2.pla, window, preferred.device) & (preferred != wrong)
                if altered.any():
                    windows.append((window[0], window[1], altered, preferred[altered], wrong[altered]))
            if not windows:
                raise ValueError("The code rescue has no changed position in its native projection context")
        elif component == "residual":
            for (start, stop, first, last), (_, _, target) in zip(schedule, clean, strict=True):
                local = slice(8 * (first - start), 8 * (last - start))
                keep = engine.keep65(4 * first, 4 * (last - first))
                residual_windows.append((start, stop, local, keep, target[0, local][keep]))
        else:
            raise ValueError(f"Unknown decoder component {component}")
    return GeneratedExample(take["id"], style, setting, frames, memory["text_memory"], voice,
                            clock, ref, logits.log_softmax(-1), detail, labels, rejected, windows, residual_windows)


def lexical_loss(engine, core, example, condition):
    forecast, advance, stop_logits = predicted_frames(
        engine, core, example.frames, example.memory, example.clock, cond_with_voice(condition, example.voice),
        training=True
    )
    baseline, advance_base, stop_base = example.reference
    frames = example.frames + (forecast - baseline)
    logits, _, detail = emit(core.m2, frames, len(example.code_logits))
    if example.residual_windows:
        losses = []
        for window_start, window_end, local, keep, target in example.residual_windows:
            _, _, residual = core.m2(frames[None, window_start:window_end].float())
            losses.append(F.smooth_l1_loss(residual[0, local][keep], target, reduction="none"))
        expression = torch.cat(losses).mean()
    else:
        expression = F.smooth_l1_loss(detail, example.detail)
    timing = F.smooth_l1_loss(advance, advance_base) + F.smooth_l1_loss(stop_logits, stop_base)
    lexical = logits.new_zeros(())
    keep = torch.ones(len(logits), device=logits.device, dtype=torch.bool)
    if example.labels is not None:
        keep = example.labels == example.rejected_codes
        margins = []
        for start, stop, altered, preferred, rejected in example.windows:
            window_logits, _, _ = core.m2(frames[None, start:stop].float())
            selected = window_logits[0].T[altered]
            preferred_score = selected.gather(1, preferred[:, None]).squeeze(1)
            rejected_score = selected.gather(1, rejected[:, None]).squeeze(1)
            margins.append(F.softplus(.7 + rejected_score - preferred_score))
        lexical = torch.cat(margins).mean()
    if keep.any():
        lexical = lexical + 1.5 * F.kl_div(logits[keep].log_softmax(-1), example.code_logits[keep],
                                          reduction="batchmean", log_target=True)
    return lexical + .5 * expression + .1 * timing, lexical.detach()


def aligned_target(interval, target):
    native = interval["ctc"]["end_s"] - interval["ctc"]["start_s"], interval["whisper"][1] - interval["whisper"][0]
    seconds = np.asarray(native)[:, None]
    delta = np.asarray([target["duration_change_ms"][clock][1:] for clock in ("ctc", "whisper")]) / 1000.
    rate = -np.log(np.clip((seconds + delta) / seconds, .5, 2.)).mean(axis=0)
    return np.array([target["pitch_change_st"][1:], target["periodicity_change_db"][1:], rate]).T


def acoustic_groups(args, local):
    parent_fit = args.parent / "fit-3/summary.json"
    archive = read_pinned(parent_fit, digest(parent_fit))
    aligned = read_pinned(args.parent / "fit-3/aligned.json", archive["aligned_sha256"])
    groups = defaultdict(lambda: defaultdict(list))
    intervals = {}
    for case in aligned["rows"]:
        if case["split"] != "train":
            continue
        key = args.parent, case["id"], case["style"]
        for word in case["words"]:
            index = word["index"]
            groups[key][index].append(word["targets"])
            intervals[key, index] = word["native"]
    for case in local["rows"]:
        source = Path(case["native"]["root"])
        if source not in (args.parent, args.response / "local-stock"):
            raise ValueError("A local anchor refers to an unregistered native source")
        key = source, case["native"]["id"], case["style"]
        for word in case["targets"]:
            index = word["index"]
            span = word["native_interval"]
            if intervals.get((key, index), span) != span:
                raise ValueError("Original and added word timings disagree")
            intervals[key, index] = span
            groups[key][index].append(aligned_target(span, word))
    return {key: [{"index": index, "native": intervals[key, index], "targets": np.mean(values, axis=0).tolist()}
                  for index, values in items.items()] for key, items in groups.items()}


def run(args):
    recipe = read_pinned(args.response / "graded-lexical-rehearsal-registration.json", args.registration_sha256)
    pins = recipe["sources"]
    plan_path = args.response / "plan.json"
    plan = read_pinned(plan_path, (args.response / "plan.sha256").read_text().strip())
    previous_plan = read_pinned(args.parent / "registration.json", pins["script_registration"])
    present = {row["id"] for row in previous_plan["rows"] if row["split"] == "train"}
    code_rows, clean_rows = recipe["code_contrasts"], recipe["clean_grade_rehearsal"]
    if any(row["script"] not in present for row in (*code_rows, *clean_rows)):
        raise ValueError("The lexical optimizer would see a held script")
    local = read_pinned(args.response / "local-native-aligned.json", pins["local_targets"])
    group = acoustic_groups(args, local)
    if any(identifier in recipe["protected_held_scripts"] for _, identifier, _ in group):
        raise ValueError("An acoustic target crossed the protected split")
    parent_fit = read_pinned(args.parent / "fit-3/summary.json", plan["fit_sha256"])
    checkpoint = args.parent / "fit-3/conditions.safetensors"
    if digest(checkpoint) != parent_fit["checkpoint_sha256"]:
        raise ValueError("The signed parent delivery checkpoint changed")
    vectors = load_file(checkpoint)["global_condition"]
    styles = sorted(set(parent_fit["styles"]) | {style for _, _, style in group})
    inherited = {style: vector for style, vector in zip(parent_fit["styles"], vectors, strict=True)}
    values = torch.stack([inherited.get(style, torch.zeros_like(vectors[0])) for style in styles])
    decoded = read_pinned(args.response / "grade-training-word-drift.json", pins["word_drift"])
    original_path = args.response / "capture-train/source.json"
    identity = read_pinned(original_path, decoded["capture_source_sha256"])
    native = {row["id"]: row for row in read_pinned(args.response / "capture-train/summary.json", pins["capture"])["rows"]}
    original_observed = args.parent / "mels/summary.json"
    original = read_pinned(original_observed, parent_fit["mels_sha256"])
    previous = capture_assets(args.parent, original["capture_summary_sha256"])
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    torch.manual_seed(20261215)
    controls = LexicalCondition(values.cuda())
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    repair = [generated_example(args, engine, core, controls, styles, plan, previous, native, row, True)
              for row in code_rows]
    rehearsal = [generated_example(args, engine, core, controls, styles, plan, previous, native, row, False)
                 for row in clean_rows]
    anchored, assets = [], {}
    for i, ((source, identifier, style), targets) in enumerate(group.items(), 1):
        if source not in assets:
            receipt = source / "mels/summary.json"
            observation = read_pinned(receipt, digest(receipt))
            if digest(receipt) not in {row["mels_sha256"] for row in local["native_sources"]}:
                raise ValueError("Unexpected mels for local acoustic fitting")
            archived_source = read_pinned(source / "capture/source.json", observation["capture_source_sha256"])
            saved = capture_assets(source, observation["capture_summary_sha256"])
            metadata = {row["id"]: row for row in observation["rows"]}
            indices = {name: index for index, name in enumerate(saved)}
            assets[source] = saved, metadata, archived_source["seed"], indices
        saved, metadata, seed, indices = assets[source]
        torch.manual_seed(seed + indices[identifier])
        sample = prepare(source, engine, core, {"style": style}, saved[identifier], metadata[identifier], targets)
        if sample is not None:
            anchored.append(sample)
        print(f"prepare {i}/{len(group)} {identifier} {style}", flush=True)
    if not anchored or not repair:
        raise ValueError("The optimizer did not load the registered acoustic and hard-code data")
    optimizer = torch.optim.AdamW(controls.parameters(), lr=.0025, foreach=False)
    schedule = [("code", row) for row in repair] + [("retained", row) for row in rehearsal]
    schedule += [("acoustic", row) for row in anchored]
    acoustic_index = {(row.identifier, row.style): index for index, row in enumerate(anchored)}
    diversity = Counter((lane, row.style) for lane, row in schedule)
    losses = []
    total = 2 * len(schedule)
    for epoch in range(2):
        order = Random(20261215 + epoch).sample(schedule, len(schedule))
        for lane, example in order:
            optimizer.zero_grad(set_to_none=True)
            style_id = styles.index(example.style)
            if lane == "acoustic":
                grade = (acoustic_index[example.identifier, example.style] + epoch) % 2
                condition = controls(style_id, float(grade), 1.)
                loss, detail = objective(engine, core, example, condition, grade)
                weight = .75
            else:
                condition = controls(style_id, *example.setting)
                loss, detail = lexical_loss(engine, core, example, condition)
                weight = .8 if lane == "code" else 1.
            weight /= np.sqrt(diversity[lane, example.style])
            (weight * loss + .25 * condition.square().mean()).backward()
            gradient = torch.nn.utils.clip_grad_norm_(controls.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append({"lane": lane, "id": example.identifier if lane == "acoustic" else example.key,
                           "style": example.style, "loss": float(loss.detach()), "detail": detail.tolist(),
                           "gradient": float(gradient)})
            print(f"update {len(losses)}/{total} {lane} {example.style} loss={float(loss.detach()):.6f}", flush=True)
    path = args.out / "conditions.safetensors"
    with torch.no_grad():
        conditions = torch.stack([torch.stack([controls(index, blend, level) for _, blend, level in NOMINAL_GRADES])
                                  for index in range(len(styles))])
    save_file({"global_condition": conditions.cpu().contiguous()}, path)
    write_json(args.out / "summary.json", {
        "scope": "Generated-history lexical rehearsal and original paired acoustic training",
        "registration_sha256": args.registration_sha256, "parent_fit_sha256": plan["fit_sha256"],
        "plan_sha256": digest(plan_path), "conditions_sha256": digest(path), "styles": styles,
        "grades": [key for key, _, _ in NOMINAL_GRADES], "repairs": len(repair), "retained_rehearsals": len(rehearsal),
        "code_target_positions": sum(sum(int(mask.sum()) for _, _, mask, _, _ in row.windows) for row in repair),
        "lookahead_only_repairs": [row.key for row in repair if torch.equal(row.labels, row.rejected_codes)],
        "acoustic_examples": len(anchored), "acoustic_words": sum(len(row.targets) for row in anchored),
        "protected_held_scripts": recipe["protected_held_scripts"], "updates": losses,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "response", "out", "audit", "model", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
