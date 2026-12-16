"""Measure where native Talker cue conditioning reaches the E2 mel clock."""

from argparse import ArgumentParser
from collections import Counter
import importlib
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from audit_e2_voiced_laugh_targets import load_optimizer, trial_masks
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_voiced_laugh_support import verify_target_receipts
from prepare_talker_codec_alignment import emitted_codes
from score_e2_packet_lookahead import HOP, SAMPLE_RATE
from training_suite.training.sophon_voice.audit import _verified_sources


def compiler(args, identity):
    audit = read_pinned(args.audit, identity["audit_sha256"])
    upstream = args.upstream.resolve()
    if _verified_sources(upstream, identity["upstream_commit"]) != audit["upstream_sources"]:
        raise ValueError("The original Talker compiler changed")
    source = upstream / "sophon_expressive"
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if digest(args.model / "talker220" / name) != audit["assets"][f"talker220/{name}"]["sha256"]:
            raise ValueError(f"The original Talker {name} changed")
    sys.path.insert(0, str(source))
    os.environ["SOPHON_MODEL_DIR"] = str(args.model.resolve())
    engine = importlib.import_module("engine220")
    if Path(engine.__file__).resolve() != source / "engine220.py" or not engine.EVTOK:
        raise ValueError("Use the audited Talker with native event tokens enabled")
    tokenizer = AutoTokenizer.from_pretrained(args.model / "talker220", local_files_only=True)
    return engine, tokenizer


def token_state(engine, tokenizer, captured):
    """Capture the conditioning arguments to the original compiler before model execution."""

    class Prepared(Exception):
        pass

    inputs = {}

    def observe_prep(model, tok, texts, languages, conditions):
        condition = (conditions[0] or {})
        ids = condition.get("ids")
        if ids is None:
            ids = list(tok(texts[0], add_special_tokens=False).input_ids)
            ids.append(tok.convert_tokens_to_ids("<|im_end|>"))
        inputs["ids"] = ids
        inputs["events"] = condition.get("evv", torch.zeros(len(ids), engine.S.EVD_))
        raise Prepared

    session = engine.Session(SimpleNamespace(tok=tokenizer, eng=SimpleNamespace(Smax=1024), m=None),
                             captured["language"], None, None)
    session.add_text(captured["tagged_text"])
    session.finish()
    with patch.object(engine.FG, "prep", observe_prep):
        try:
            session.refresh(session.c, 0)
        except Prepared:
            pass
    clock = captured["text_alignment"]
    if inputs["ids"] != clock["token_ids"] or clock["text_context_length"]:
        raise ValueError(f"Native compiler and recorded cursor disagree on {captured['id']}")
    return inputs["events"][:, :engine.S.EV_NC + len(engine.MK.SP)]


def mel_state(events, captured, row):
    """Expand the captured pre-step state using the Talker’s 26-to-25 code clock."""
    cursors = captured["text_alignment"]["pre_step_cursors"]
    ends = [plan[3] for plan in captured["native_adapter_plans"]]
    starts = [plan[2] for plan in captured["native_adapter_plans"]]
    if (not ends or not cursors or starts != [0, *ends[:-1]] or ends[-1] != len(cursors)
            or captured["latent_shape"][0] != len(cursors)
            or not all(lo < hi for lo, hi in zip(starts, ends, strict=True))):
        raise ValueError(f"Incomplete native adapter clock on {captured['id']}")
    offsets = torch.tensor([2 * emitted_codes(i) for i in range(len(cursors) + 1)])
    frames = row["frames"]
    if (int(offsets[-1]) != frames or captured["replay_samples"] != frames * HOP
            or captured["waveform_sha256"] != row["waveform_sha256"]):
        raise ValueError(f"Native event clock and E2 waveform disagree on {captured['id']}")
    return events[cursors].repeat_interleave(offsets.diff(), dim=0)


def capture_tables(args, identity):
    inventory = read_pinned(args.fitting_inventory, args.fitting_inventory_sha256)
    for source in inventory["sources"]:
        root = Path(source["root"]).resolve()
        mel = read_pinned(root / "context/summary.json", source["target_sha256"])
        capture = read_pinned(root / "render/summary.json", mel["capture_sha256"])
        native = read_pinned(root / "render/source.json", mel["source_sha256"])
        if (not capture["planned"] == capture["completed"] == capture["replay_exact"] == len(capture["rows"])
                or native["upstream_commit"] != identity["upstream_commit"]
                or native["sample_rate_hz"] != SAMPLE_RATE or not native["cursors"]):
            raise ValueError(f"Complete, byte-exact native cursor evidence required for {root}")
        yield root, {row["id"]: row for row in capture["rows"]}


def run(args):
    torch.set_num_threads(2)
    policy, _, identity, corpus, teachers = load_optimizer(args)
    admitted = verify_target_receipts(args)
    tables = dict(capture_tables(args, identity))
    engine, tokenizer = compiler(args, identity)
    laugh_index = engine.S.EV_NC + engine.MK.SP["laughter"]
    totals = Counter()
    rows = []
    for index, (archive, row, item, anchors) in enumerate(corpus, 1):
        name = row["id"]
        captured = tables[archive][name]
        if captured["tagged_text"] != item["tagged"]:
            raise ValueError(f"Captured native request differs from the optimizer panel on {name}")
        state = mel_state(token_state(engine, tokenizer, captured), captured, row)
        teacher = teachers[archive, name]
        span = state[:, laugh_index].bool()
        extra = torch.zeros_like(span)
        measured = None
        if item["cue"] == "laugh on words":
            evidence = admitted[str(archive), name]
            measured, _, _, _, expanded = trial_masks(teacher, item, anchors, policy, evidence["edge_seconds"])
            added = expanded & ~teacher.learn
            if int(added.sum()) != evidence["new_target_frames"]:
                raise ValueError(f"Reconstructed word-interior labels differ on {name}")
            if evidence["admitted"]:
                extra = added
        protected = teacher.preserve & ~extra
        counts = {"span_frames": int(span.sum()), "interior_frames": int(extra.sum()),
                  "interior_in_span": int((extra & span).sum()), "protected_frames": int(protected.sum()),
                  "protected_in_span": int((protected & span).sum()),
                  "legacy_frames": int(teacher.learn.sum()), "legacy_in_span": int((span & teacher.learn).sum())}
        active = torch.where(span)[0]
        clock = [int(active[0]) * HOP / SAMPLE_RATE, (int(active[-1]) + 1) * HOP / SAMPLE_RATE] if len(active) else None
        edges = torch.diff(torch.nn.functional.pad(span.to(torch.int8), (1, 1)))
        runs = list(zip(torch.where(edges == 1)[0].tolist(), torch.where(edges == -1)[0].tolist(), strict=True))
        rows.append({"source": str(archive), "id": name, "cue": item["cue"], "mel_frames": len(state),
                     "waveform_sha256": row["waveform_sha256"], "native_span_s": clock,
                     "native_span_frames": runs, "observed_cue_s": measured, "counts": counts})
        totals.update(counts)
        print(f"progress {index}/{len(corpus)} verify compiled cue state for {name}", flush=True)
    comparable = [row for row in rows if row["native_span_s"] and row["observed_cue_s"]]
    differences = [[(row["native_span_s"][offset] - row["observed_cue_s"][offset]) * 1000 for row in comparable]
                   for offset in range(2)]
    return {"scope": "Optimizer-only, full-text native cue-state diagnostic",
            "fitting_inventory_sha256": args.fitting_inventory_sha256, "phase_plan_sha256": args.phase_plan_sha256,
            "additional_evidence_sha256": args.additional_evidence_sha256, "audit_sha256": identity["audit_sha256"],
            "summary": {"counts": dict(totals), "clock_pairs": len(comparable),
                        "onset_and_offset_median_signed_ms": [median(x) if x else None for x in differences],
                        "onset_and_offset_median_absolute_ms": [median(map(abs, x)) if x else None for x in differences]},
            "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "parent-fitting-inventory",
                 "parent-phase-plan", "mel-audit", "native-render", "word-score", "additional-evidence", "audit",
                 "upstream", "model", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("target", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "mel-audit", "native-render",
                 "word-score", "additional-evidence"):
        cli.add_argument("--" + name + "-sha256", required=True)
    args = cli.parse_args()
    write_json(args.out, run(args))
