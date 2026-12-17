"""Learn a bounded terminal acoustic residual using independently auditable native pairs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from score_native_audibility import evaluate
from fit_laugh_excitation import load_mel


class TerminalMelRepair(nn.Module):
    """A small, causal acoustic correction shared by every script and speaker."""

    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(80, 48, 1)
        self.temporal = nn.Conv1d(48, 48, 5)
        self.output = nn.Conv1d(48, 80, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel):
        hidden = F.silu(self.input((mel + 6.) / 4.))
        hidden = F.silu(self.temporal(F.pad(hidden, (4, 0)))) + hidden
        delta = 4. * torch.tanh(self.output(hidden))
        # A pending terminal decode may have three 16-frame chunks. The training
        # pilot operates on finalized native audio; streaming admission requires
        # verifying that these frames are still pending when the correction runs.
        length = mel.shape[-1]
        positions = torch.arange(length, device=mel.device)
        amount = ((positions - max(0, length - 48)) / 4.).clamp(0, 1)
        return delta * (.5 - .5 * torch.cos(torch.pi * amount))[None, None]


def load(path):
    return read_pinned(path, digest(path))


def register(args):
    causal = load(args.archive / "summary.json")
    originals = load(args.repeat / "registration.json")
    plan = load(args.factorial / "lexical/plan.json")
    decision = load(args.factorial / "lexical/decision.json")
    by_case = defaultdict(dict)
    for row in decision["rows"]:
        if row["variant"] == "original":
            by_case[row["id"]][row["arm"]] = row
    clocks, acoustics = {}, {}
    for key, item in plan["archives"].items():
        root = Path(item["root"])
        if digest(root / "clock-evidence.sha256") != item["pin"]:
            raise ValueError("Changed source clock")
        clocks[key] = verified_word_clocks(root, word_catalog(root))
        acoustics[key] = {row["id"]: row for row in evaluate(root)["rows"]}
    root = args.factorial / "lexical"
    clocks["new"] = verified_word_clocks(root, word_catalog(root))
    acoustics["new"] = {row["id"]: row for row in evaluate(root)["rows"]}
    rows = []
    for source in causal["archives"]:
        key = source["archive"]
        corrected = Path(source["root"])
        raw = Path(originals["archives"][key]["root"])
        raw_mels = {row["id"]: row for row in load(raw / "mels/summary.json")["rows"]}
        corrected_mels = {row["id"]: row for row in load(corrected / "mels/summary.json")["rows"]}
        for case in load(corrected / "provenance.json")["rows"]:
            identifier = f'{key}-{case["id"]}'
            name = case["id"]
            baseline, teacher = by_case[identifier]["causal-both"], by_case[identifier]["hift-serial"]
            if baseline["partition"] != case["partition"]:
                raise ValueError("Changed frozen training partition")
            b, t = baseline["target"], teacher["target"]
            original_clock, target_clock = clocks[b["archive"]][b["name"]], clocks[t["archive"]][t["name"]]
            teacher_audio = acoustics[t["archive"]][t["name"]]
            retained = all(a <= b for a, b in zip(target_clock[0], original_clock[0], strict=True)) and original_clock[1].keys() <= target_clock[1].keys()
            improved = retained and (target_clock[0] != original_clock[0] or target_clock[1].keys() > original_clock[1].keys())
            clean_teacher = (teacher_audio["full_scale_samples"] == 0 and teacher_audio["oversampled_peak_dbfs"] <= 0.)
            use_teacher = case["partition"] == "fit" and improved and clean_teacher
            fit_source = corrected_mels[name]
            chosen = raw_mels[name] if use_teacher else fit_source
            rows.append({"id": identifier, "name": name, "family": case["family"], "partition": case["partition"],
                         "text": baseline["text"], "causal_root": str(corrected), "causal": fit_source,
                         "target_root": str(raw if use_teacher else corrected), "target": chosen,
                         "repair_target": use_teacher, "source_pcm": case["causal_pcm_sha256"],
                         "target_pcm": teacher["target"]["sha256"] if use_teacher else case["causal_pcm_sha256"],
                         "source_edits": list(original_clock[0]), "target_edits": list(target_clock[0]) if use_teacher else list(original_clock[0])})
    counts = {part: sum(row["partition"] == part for row in rows) for part in sorted({row["partition"] for row in rows})}
    repairs = sum(row["repair_target"] for row in rows)
    if repairs < 1:
        raise ValueError("No permitted matched native correction teachers")
    write_json(args.out / "registration.json", {"scope": "Fitting-only lexical-improving E2 mel targets rendered through chronological native HiFT, all other fitting records rehearse causal identity. No held instruction or text feature enters the adapter.",
               "archive_sha256": digest(args.archive / "mel-evidence.sha256"), "word_sha256": digest(args.factorial / "lexical/evidence.sha256"),
               "counts": counts, "repair_targets": repairs, "rows": rows})


def fit(args):
    registration = load(args.out / "registration.json")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = TerminalMelRepair()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006)
    inputs = []
    for row in registration["rows"]:
        if row["partition"] != "fit":
            continue
        source = torch.from_numpy(load_mel(Path(row["causal_root"]), row["causal"]))[None]
        target = torch.from_numpy(load_mel(Path(row["target_root"]), row["target"]))[None]
        if source.shape != target.shape:
            raise ValueError("Fitting teacher changed the native clock")
        inputs.append((source, target - source, row["repair_target"]))
    history = []
    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(inputs)))
        Random(args.seed + epoch).shuffle(indices)
        positive, identity = [], []
        for idx in indices:
            source, target, repair = inputs[idx]
            predicted = model(source)
            # Whole-utterance identity rehearsal with emphasis on independently
            # admitted nonzero terminal teacher differences.
            mask = (target.abs().amax(dim=1, keepdim=True) > .02).float()
            weight = 1. + 9. * mask
            loss = (F.smooth_l1_loss(predicted, target, reduction="none") * weight).mean()
            loss = loss * (5. if repair else 1.) + .03 * predicted.square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            (positive if repair else identity).append(float(loss.detach()))
        stats = {"epoch": epoch, "updates": epoch * len(inputs), "repair_loss": float(np.mean(positive)), "identity_loss": float(np.mean(identity))}
        history.append(stats)
        print(f"epoch {epoch}/{args.epochs} {stats}", flush=True)
        if epoch in (4, 8, args.epochs):
            path = args.out / f"epoch-{epoch}.safetensors"
            save_file({key: val.detach().contiguous() for key, val in model.state_dict().items()}, str(path))
            stats["checkpoint_sha256"] = digest(path)
    write_json(args.out / "fit.json", {"scope": "Native acoustic target feasibility fit with causal identity rehearsal. Calibration on actual decoded PCM must select any candidate.",
               "registration_sha256": digest(args.out / "registration.json"), "seed": args.seed, "epochs": history,
               "updates": len(inputs) * args.epochs, "fit_examples": len(inputs), "repair_examples": sum(x[2] for x in inputs)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "fit"))
    parser.add_argument("--out", required=True, type=Path)
    for name in ("archive", "repeat", "factorial"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    if args.phase == "register":
        register(args)
    else:
        fit(args)
