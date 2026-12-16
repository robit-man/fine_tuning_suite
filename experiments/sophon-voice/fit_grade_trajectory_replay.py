"""Fit graded delivery corrections from newly generated native word and timing evidence."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_graded_lexical_rehearsal import GeneratedExample, contributing_code_mask, lexical_loss, native_codes
from fit_laugh_text_trajectory import predicted_frames
from fit_native_delivery import decode
from fit_talker_code_targets import emit
from probe_graded_codec_residual import components


GRADES = ("low", "medium", "high")


class ReplayCorrection(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.register_buffer("initial", initial)
        self.offset = nn.Parameter(torch.zeros_like(initial))

    def forward(self, style, grade):
        return self.initial[style, grade] + .025 * self.offset[style, grade].tanh()


def overstay_alignment(failed, clean):
    """Map excess generated steps to the clean utterance's last step on the same token."""
    clean_steps = {}
    clean_counts = Counter(clean)
    failed_counts = Counter(failed)
    for index, cursor in enumerate(clean):
        clean_steps[cursor] = index
    seen = Counter()
    bad_indices, good_indices = [], []
    for index, cursor in enumerate(failed):
        seen[cursor] += 1
        if (cursor in clean_counts and failed_counts[cursor] >= clean_counts[cursor] + 2
                and seen[cursor] >= clean_counts[cursor]):
            bad_indices.append(index)
            good_indices.append(clean_steps[cursor])
    return bad_indices, good_indices


class Evidence:
    def __init__(self, folder, takes, engine, core, *, stock_evidence=None):
        self.folder, self.takes, self.engine, self.core = folder, takes, engine, core
        self.data = {}
        self.stock_evidence = stock_evidence

    def read(self, identifier):
        take = self.takes[identifier]
        path = self.folder / f"{identifier}.safetensors"
        if identifier not in self.data:
            if digest(path) != take["latent_sha256"]:
                raise ValueError(f"Changed native text memory or frames for {identifier}")
            self.data[identifier] = load_file(path, device="cuda")
        return take, self.data[identifier]

    def anchor(self, take):
        identifier = take["id"]
        script = identifier.removesuffix("-stock") if identifier.endswith("-stock") else identifier.rsplit("-", 2)[0]
        original = self.stock_evidence or self
        _, stock = original.read(f"{script}-stock")
        return stock.get("text_condition")

    @torch.no_grad()
    def lexical(self, item, donor_id=None, expected_differences=None):
        take, data = self.read(item["id"])
        clock, frames, memory = take["text_alignment"], data["frames"], data["text_memory"]
        engine, core = self.engine, self.core
        reference = predicted_frames(engine, core, frames, memory, clock, data.get("text_condition"), training=False)
        count = take["replay_samples"] // 960
        logits, _, detail = emit(core.m2, frames, count)
        labels = rejected = None
        windows = []
        if donor_id is not None:
            donor, clean = self.read(donor_id)
            schedule = take["native_adapter_plans"]
            if any(take[field] != donor[field] for field in
                   ("text_alignment", "native_adapter_plans", "native_decoder_batches", "replay_samples")):
                raise ValueError("Hard-code rehearsal needs the verified matching native timeline")
            positive = components(core.m2, clean["frames"], schedule)
            negative = components(core.m2, frames, schedule)
            labels = native_codes(engine, donor, positive)
            rejected = native_codes(engine, take, negative)
            if len(labels) != len(logits) or int((labels != rejected).sum()) != expected_differences:
                raise ValueError("Native generated codec labels differ from the measured swap")
            for window, gold, base in zip(schedule, positive, negative, strict=True):
                preferred, wrong = gold[0][0], base[0][0]
                altered = contributing_code_mask(engine, core.m2.pla, window, preferred.device) & (preferred != wrong)
                if altered.any():
                    windows.append((window[0], window[1], altered, preferred[altered], wrong[altered]))
            if not windows:
                raise ValueError("A qualified hard-code swap lacks a contributing code difference")
        return GeneratedExample(take["id"], item["style"], (item["grade"],), frames, memory, self.anchor(take),
                                clock, reference, logits.log_softmax(-1), detail, labels, rejected, windows)

    @torch.no_grad()
    def residual(self, item, donor_id):
        take, _ = self.read(item["id"])
        donor, clean = self.read(donor_id)
        if any(take[field] != donor[field] for field in
               ("text_alignment", "native_adapter_plans", "native_decoder_batches", "replay_samples")):
            raise ValueError("Residual rehearsal requires a verified matching native timeline")
        anchor = self.lexical(item)
        _, _, target = emit(self.core.m2, clean["frames"], len(anchor.code_logits))
        if target.shape != anchor.detail.shape or not torch.isfinite(target).all() or torch.equal(target, anchor.detail):
            raise ValueError("Residual swap requires changed finite continuous conditioning on the same grid")
        return replace(anchor, detail=target)

    @torch.no_grad()
    def timing(self, item):
        failed, bad = self.read(item["id"])
        donor, good = self.read(item["donor_id"])
        failed_clock, clean_clock = failed["text_alignment"], donor["text_alignment"]
        indices, targets = overstay_alignment(failed_clock["pre_step_cursors"], clean_clock["pre_step_cursors"])
        clean_state, _ = decode(
            self.core.m, self.engine.S, good["frames"], good["text_memory"], clean_clock,
            clean_clock["pre_step_cursors"], good.get("text_condition"),
        )
        advance = clean_state.advance_logits[0, targets].float().softmax(-1)
        return item, failed, bad, donor, good, indices, advance

    def timing_loss(self, example, condition):
        _, failed, bad, donor, good, indices, advance = example
        clock = donor["text_alignment"]
        base = self.anchor(donor)
        voice = condition if base is None else base + condition
        clean, _ = decode(self.core.m, self.engine.S, good["frames"], good["text_memory"], clock,
                          clock["pre_step_cursors"], voice)
        stop = clean.stop_logits[0].float()
        loss = .2 * (F.softplus(stop[:-1]).mean() + F.softplus(-stop[-1]))
        if indices:
            bad_clock = failed["text_alignment"]
            forecast, _ = decode(self.core.m, self.engine.S, bad["frames"], bad["text_memory"], bad_clock,
                                 bad_clock["pre_step_cursors"], voice)
            observed = forecast.advance_logits[0, indices].float().log_softmax(-1)
            loss = loss + F.kl_div(observed, advance, reduction="batchmean")
        return loss


def run(args):
    path = args.root / "contrasts.json"
    contrasts = read_pinned(path, args.contrasts_sha256)
    swap = read_pinned(args.root / "codec-probe-verdict.json", args.codec_sha256)
    plan = read_pinned(args.root / "plan.json", contrasts["plan_sha256"])
    folder = args.root / "capture-train"
    capture = read_pinned(folder / "summary.json", contrasts["capture_sha256"])
    identity = read_pinned(folder / "source.json", contrasts["capture_source_sha256"])
    if identity["response_split"] != "train" or identity["response_plan_sha256"] != contrasts["plan_sha256"]:
        raise ValueError("Optimization requires both native generated training-only clocks")
    fit_path = args.current_root / plan["current"]["fit"]
    fit = read_pinned(fit_path, plan["current"]["sha256"])
    weights = fit_path.with_name("conditions.safetensors")
    if digest(weights) != fit["conditions_sha256"] or digest(weights) != identity["current_conditions_sha256"]:
        raise ValueError("The correction must warm start from the captured current checkpoint")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    evidence = Evidence(folder, {row["id"]: row for row in capture["rows"]}, engine, core)
    paired = {row["id"]: row for row in contrasts["pairs"]}
    schedule = []
    for row in swap["rows"]:
        edits = row["edits"]
        if args.residual_rehearsal and not any(candidate > guard for candidate, guard in
                                               zip(edits["failed"], edits["retained"], strict=True)):
            continue
        if row["different_codes"] > 0 and edits["code"] == [0, 0] and any(edits["failed"]):
            item = paired[row["script"]]
            if row["retained"] != item["donor_id"]:
                raise ValueError("Verified codec donor changed")
            schedule.append(("code", item, evidence.lexical(item, row["retained"], row["different_codes"])))
        if args.residual_rehearsal and restores_residual(edits):
            item = paired[row["script"]]
            if row["retained"] != item["donor_id"]:
                raise ValueError("Verified residual donor changed")
            schedule.append(("residual", item, evidence.residual(item, row["retained"])))
    timing = contrasts["timing_pairs"]
    for item in timing:
        schedule.append(("timing", item, evidence.timing(item)))
    repairs = len(schedule)
    if not repairs:
        raise ValueError("No measured fresh history supplies a repair objective")
    groups = {}
    for item in contrasts["clean_current_rehearsal"]:
        groups.setdefault((item["style"], item["grade"]), []).append(item)
    retained = (item for key, items in groups.items()
                for item in Random(f"generated-retention-1-{key}").sample(items, min(4, len(items))))
    for item in retained:
        schedule.append(("retained", item, evidence.lexical(item)))
    initial = load_file(weights, device="cuda")["global_condition"]
    control = ReplayCorrection(initial)
    optimizer = torch.optim.AdamW(control.parameters(), lr=.06, foreach=False)
    counts = Counter((lane, item["style"]) for lane, item, _ in schedule)
    history = []
    for epoch in range(2):
        for lane, item, prepared in Random(20261217 + epoch).sample(schedule, len(schedule)):
            style, grade = fit["styles"].index(item["style"]), GRADES.index(item["grade"])
            condition = control(style, grade)
            optimizer.zero_grad(set_to_none=True)
            if lane == "timing":
                objective = evidence.timing_loss(prepared, condition)
            else:
                objective, _ = lexical_loss(engine, core, prepared, condition)
            loss = objective / counts[lane, item["style"]] ** .5 + .1 * (condition - initial[style, grade]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(control.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            history.append({"lane": lane, "id": item["id"], "loss": float(objective.detach())})
            print(f"update {len(history)}/{2 * len(schedule)} {lane} {item['style']} loss={history[-1]['loss']:.6f}", flush=True)
    path = args.out / "conditions.safetensors"
    with torch.no_grad():
        save_file({"global_condition": (initial + .025 * control.offset.tanh()).cpu().contiguous()}, path)
    lanes = Counter(lane for lane, _, _ in schedule)
    write_json(args.out / "summary.json", {
        "scope": "Bounded lexical and cursor correction on verified autoregressive training histories",
        "plan_sha256": fit["plan_sha256"], "parent_fit_sha256": fit["parent_fit_sha256"],
        "protected_held_scripts": fit["protected_held_scripts"], "styles": fit["styles"], "grades": list(GRADES),
        "conditions_sha256": digest(path), "contrast_sha256": args.contrasts_sha256, "codec_sha256": args.codec_sha256,
        "warm_start_sha256": plan["current"]["sha256"], "lanes": dict(lanes), "updates": history,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
    })


def restores_residual(edits):
    counts = list(zip(edits["failed"], edits["retained"], edits["code"], edits["residual"], strict=True))
    return (any(failed > guard and code > guard for failed, guard, code, _ in counts)
            and all(residual <= min(failed, guard) for failed, guard, _, residual in counts)
            and any(residual < failed for failed, _, _, residual in counts))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "current-root", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("contrasts-sha256", "codec-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--residual-rehearsal", action="store_true")
    run(parser.parse_args())
