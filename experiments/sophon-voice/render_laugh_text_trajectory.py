"""Evaluate learned laughter memory using fresh autoregressive Talker speech."""

from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys

from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_laugh_text_trajectory import LaughterMemory, laughter_marks
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, delivery_panel_digest


def held_requests(plan, capture):
    archived = {row["id"]: (index, row) for index, row in enumerate(capture["rows"])}
    pairs = [pair for pair in plan["rows"] if pair["split"] == "dev"]
    requests = []
    # Preserve the former render order and original seeds of all stock controls.
    for arms in ((("neutral", "neutral", 0.), ("directed", "zero", 0.)),
                 (("directed", "half", .5), ("directed", "full", 1.))):
        for pair in pairs:
            for source, arm, strength in arms:
                offset, prior = archived[pair["native"][source]]
                requests.append({
                    "id": f'{pair["id"]}-{arm}', "script": pair["id"], "arm": arm,
                    "language": prior["language"], "tagged_text": prior["tagged_text"], "text": pair["text"],
                    "strength": strength, "seed_offset": offset, "stock_sha256": prior["waveform_sha256"],
                    "stock_id": prior["id"],
                })
    if not requests:
        raise ValueError("The held laughter cohort is missing")
    return requests


def rehearsal_requests(plan, capture, training_ids):
    archived = {row["id"]: (index, row) for index, row in enumerate(capture["rows"])}
    requests = []
    for pair in plan["rows"]:
        if pair["split"] != "train" or pair["id"] not in training_ids:
            continue
        offset, prior = archived[pair["native"]["directed"]]
        for arm, strength in (("half", .5), ("full", 1.)):
            requests.append({
                "id": f'{pair["id"]}-{arm}', "script": pair["id"], "arm": arm,
                "language": prior["language"], "tagged_text": prior["tagged_text"], "text": pair["text"],
                "strength": strength, "seed_offset": offset, "stock_sha256": prior["waveform_sha256"],
                "stock_id": prior["id"],
            })
    if len(requests) != 2 * len(training_ids) or not requests:
        raise ValueError("Rehearsal must use every registered fitting script and exclude held scripts")
    return requests


def patch_runtime(engine, requests, control):
    original_session = engine.Session
    prepare_original = engine.FG.prep
    assigned = iter(requests)
    strength = 0.

    class RegisteredSession(original_session):
        def __init__(self, *args):
            super().__init__(*args)
            self.request = next(assigned)

        def add_text(self, text):
            if text != self.request["tagged_text"] or self.lang != self.request["language"]:
                raise ValueError("The runtime utterance differs from the registered held request")
            return super().add_text(text)

        def refresh(self, *args, **kwargs):
            nonlocal strength
            previous, strength = strength, self.request["strength"]
            try:
                return super().refresh(*args, **kwargs)
            finally:
                strength = previous

    def prepare(model, tokenizer, texts, languages, conditions=None):
        original = prepare_original(model, tokenizer, texts, languages, conditions)
        if not strength:
            return original
        if len(original) != 1:
            raise ValueError("Use one registered native session per comparison render")
        memory, count, offset, voice = original[0]
        marks = laughter_marks(engine, memory, count, offset, (conditions or [None])[0])
        if not marks.any():
            raise ValueError("A positive-strength request lost its original compiled laughter cue")
        modified = control.to(memory.device)(memory, marks, strength)
        return [(modified, count, offset, voice)]

    engine.Session = RegisteredSession
    engine.FG.prep = prepare


def run(args):
    root = args.root
    recipe = read_pinned(root / "trajectory-plan.json", args.plan_sha256)
    pins = read_pinned(root / "fit-pins.json", recipe["pins_sha256"])
    plan = read_pinned(root / "plan.json", pins["plan"])
    mels = read_pinned(root / "mels/summary.json", pins["mels"])
    capture = read_pinned(root / "capture/summary.json", mels["capture_summary_sha256"])
    identity = read_pinned(root / "capture/source.json", mels["capture_source_sha256"])
    audit = read_pinned(args.audit, identity["audit_sha256"])
    fit = read_pinned(root / "fit/summary.json", args.fit_sha256)
    if fit["plan_sha256"] != args.plan_sha256:
        raise ValueError("The learned text control used another trajectory plan")
    weights = root / "fit/text-control.safetensors"
    if digest(weights) != fit["checkpoint_sha256"]:
        raise ValueError("The learned text control changed")
    if _verified_sources(args.upstream, identity["upstream_commit"]) != audit["upstream_sources"]:
        raise ValueError("Held inference requires the pinned native Talker")
    verify_speech_assets(args.model, audit)
    if args.rehearsal:
        labels = read_pinned(root / "word-dynamics/labels.json", recipe["labels_sha256"])
        requests = rehearsal_requests(plan, capture, {row["script"] for row in labels["rows"]["train"]})
    else:
        requests = held_requests(plan, capture)
    panel = [[row["id"], row["language"], row["tagged_text"]] for row in requests]
    seed = identity["seed"]
    seeds = {row["id"]: seed + row["seed_offset"] for row in requests}
    no_global_conditions = {row["id"]: None for row in requests}
    os.environ.update(
        SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2",
        E2V2_CFG="0", E2V2_KVC="1",
    )
    source = (args.upstream / "sophon_expressive").resolve()
    sys.path.insert(0, str(source))
    engine = importlib.import_module("engine220")
    if identity.get("weight_storage") == "host_embeddings_native_graph_precision":
        if Path(engine.S.__file__).resolve() != source / "talker220_model.py":
            raise ValueError("Compact capture loaded an unexpected Talker model")
        use_host_embeddings(engine.S)
        keep_graph_weights_in_native_precision(engine.S, decoder=True)
    control = LaughterMemory(audit["representation"]["talker_hidden_width"], recipe["rank"], recipe["bound"])
    control.load_state_dict(load_file(weights), strict=True)
    control.eval().requires_grad_(False)
    patch_runtime(engine, requests, control)
    out = root / ("rehearsal" if args.rehearsal else "held")
    out.mkdir(mode=0o700)
    write_json(out / "requests.json", {"plan_sha256": args.plan_sha256, "rows": requests})
    run_identity = {
        "audit_sha256": identity["audit_sha256"], "voice_sha256": identity["voice_sha256"],
        "model": audit["model"], "upstream_commit": identity["upstream_commit"],
        "checkpoint_sha256": fit["checkpoint_sha256"], "fit_sha256": args.fit_sha256,
        "request_map_sha256": digest(out / "requests.json"),
        "weight_storage": identity["weight_storage"],
        "delivery_panel_sha256": delivery_panel_digest(no_global_conditions, seeds),
    }
    generated = capture_targets(
        upstream=args.upstream, model_dir=args.model, output=out / "native",
        panel=panel, seed=seed, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=run_identity,
        max_audio_hours=.25, track_cursors=True, track_advance=True,
        delivery_conditions=no_global_conditions, case_seeds=seeds,
    )
    if generated["completed"] != len(requests) or generated["replay_exact"] != len(requests):
        raise ValueError("Fresh Talker output did not all complete with byte-exact decoder replay")
    observations = []
    for request, row in zip(requests, generated["rows"], strict=True):
        if row["id"] != request["id"]:
            raise ValueError("Fresh Talker output order changed")
        observations.append({
            **request,
            "file": f'native/{request["id"]}.wav',
            "samples": row["replay_samples"], "waveform_sha256": row["waveform_sha256"],
            "stock_exact": row["waveform_sha256"] == request["stock_sha256"],
        })
    write_json(out / "summary.json", {
        "scope": ("Fresh native fitting-script generation for acoustic rehearsal" if args.rehearsal else
                  "Fresh original Talker generation under pinned per-script seeds"),
        "weights_sha256": fit["checkpoint_sha256"], "pins_sha256": recipe["pins_sha256"],
        "capture_summary_sha256": digest(out / "native/summary.json"), "rows": observations,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan-sha256", "fit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--rehearsal", action="store_true")
    run(parser.parse_args())
