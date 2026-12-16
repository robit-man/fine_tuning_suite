"""Separate hard-code and continuous E2 changes on matched fitting-only speech."""

from argparse import ArgumentParser
from pathlib import Path
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def original(capture, take):
    base = take["id"]
    waveform = capture / f"{base}.wav"
    latent = capture / f"{base}.safetensors"
    if digest(waveform) != take["waveform_sha256"] or digest(latent) != take["latent_sha256"]:
        raise ValueError(f"Changed original waveform or frame tensor for {base}")
    with wave.open(str(waveform), "rb") as stream:
        pcm = stream.readframes(stream.getnframes())
    return load_file(latent, device="cuda")["frames"], pcm


def components(adapter, frames, schedule):
    rows = []
    for start, stop, _, _ in schedule:
        logits, released, residual = adapter(frames[None, start:stop].float())
        codes = logits.argmax(dim=1)
        embedded = adapter.pla(adapter.emb(codes)).repeat_interleave(2, dim=1)
        if not torch.equal((embedded + residual).transpose(1, 2), released):
            raise ValueError("The hard code and residual decomposition did not reconstruct native conditioning")
        rows.append((codes, embedded, residual))
    return rows


def render(engine, core, row, frames, conditioning):
    original = engine.ad_batch
    available = iter(conditioning)
    seen = 0

    def swap(active_core, values):
        nonlocal seen
        if active_core is not core or len(values) != 1:
            raise ValueError("Expected one fixed original adapter window")
        seen += 1
        return [next(available)]

    engine.ad_batch = swap
    try:
        pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                             row["native_decoder_batches"])
    finally:
        engine.ad_batch = original
    if seen != len(conditioning) or len(pcm) != row["replay_samples"] * 2:
        raise ValueError("Hybrid replay changed the original decoder clock")
    return pcm


def run(args):
    contrast = read_pinned(args.drift, args.drift_sha256)
    capture_path = args.capture
    capture = read_pinned(capture_path / "summary.json", contrast["capture_sha256"])
    identity = read_pinned(capture_path / "source.json", contrast["capture_source_sha256"])
    registered = {row["id"]: row for row in capture["rows"]}
    if identity.get("graded_split") == "train":
        training_plan = identity.get("script_registration_sha256")
        if identity["grading_fit_sha256"] != contrast.get("grading_fit_sha256"):
            raise ValueError("The component contrasts use a different graded fitting checkpoint")
    else:
        training_plan = identity.get("response_plan_sha256") if identity.get("response_split") == "train" else None
    if not training_plan or training_plan != contrast["plan_sha256"]:
        raise ValueError("Component probes require the sealed training-only response panel")
    matched, excluded = [], []
    for pair in contrast["pairs"]:
        if contrast.get("comparison") == "stock-factorial" and (
                pair["retained_condition"] != "stock" or pair["condition"] not in ("light", "strong")):
            raise ValueError("Stock factorial pairs must bind one stock and one registered directed grade")
        bad = registered[f"{pair['script']}-{pair['condition']}"]
        retained = registered[f"{pair['script']}-{pair['retained_condition']}"]
        if not all(bad[field] == retained[field] for field in
                   ("text_alignment", "native_adapter_plans", "native_decoder_batches", "replay_samples")):
            excluded.append(bad["id"])
            continue
        if (bad["tagged_text"] != retained["tagged_text"] or not bad["native_replay_exact"]
                or not retained["native_replay_exact"]):
            raise ValueError("The paired original schedules do not have exact native replays")
        matched.append((bad, retained))
    if not matched:
        raise ValueError("No mismatches have matching original schedules")
    engine, core = load_audited_engine(args, identity)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("Expected the audited E2 hard-code path")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"pairs": len(matched), "gpu": args.gpu})
    rows, ctc, whisper = [], [], []
    for index, (bad, retained) in enumerate(matched, 1):
        key = f"pair-{index:03d}"
        text = bad["tagged_text"]
        bad_frames, bad_pcm = original(capture_path, bad)
        retained_frames, retained_pcm = original(capture_path, retained)
        schedule = bad["native_adapter_plans"]
        with torch.no_grad():
            failed = components(core.m2, bad_frames, schedule)
            clean = components(core.m2, retained_frames, schedule)
            count, differences = 0, 0
            for window, a, b in zip(schedule, failed, clean, strict=True):
                start, _, first, stop = window
                slots = slice(4 * (first - start), 4 * (stop - start))
                keep = engine.keep65(4 * first, 4 * (stop - first))[::2]
                left, right = a[0][0, slots][keep], b[0][0, slots][keep]
                count += left.numel()
                differences += int((left != right).sum())
            arms = {}
            for label, swap_code, swap_residual in (
                ("failed", False, False), ("retained", True, True), ("code", True, False), ("residual", False, True)
            ):
                embeddings = clean if swap_code else failed
                residuals = clean if swap_residual else failed
                native = [(a[1] + b[2]).transpose(1, 2) for a, b in zip(embeddings, residuals, strict=True)]
                output = render(engine, core, bad, bad_frames, native)
                expected = {"failed": bad_pcm, "retained": retained_pcm}.get(label)
                if expected is not None and output != expected:
                    raise ValueError(f"The untouched {label} arm changed exact original PCM for {bad['id']}")
                identifier = f"{key}-{label}"
                name = f"{identifier}.wav"
                _wav(args.out / name, output)
                checksum = digest(args.out / name)
                arms[label] = {"file": name, "sha256": checksum}
                ctc.append({"parent": identifier, "speaker": "default-clone", "annotation": text,
                            "review_stratum": label, "playback": {"file": name, "sha256": checksum}})
                whisper.append({"id": identifier, "file": name, "text": text, "sample_rate_hz": 24000,
                                "samples": len(output) // 2, "waveform_sha256": checksum,
                                "language": "en", "max_arrival_gap_ms": None})
        rows.append({"id": key, "script": bad["id"], "retained": retained["id"], "text": text,
                     "emitted_codes": count, "different_codes": differences, "arms": arms})
        print(f"{index}/{len(matched)} {key} hard-code differences {differences}/{count}", flush=True)
    write_json(args.out / "ctc-input.json", {"review": ctc})
    write_json(args.out / "whisper-input.json", {"cases": whisper})
    write_json(args.out / "summary.json", {
        "scope": "Training-only E2 hard-code and continuous residual swaps with an identical original Talker timeline",
        "drift_sha256": args.drift_sha256, "capture_sha256": contrast["capture_sha256"],
        "excluded_bad_recordings": excluded, "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("capture", "drift", "audit", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("drift-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
