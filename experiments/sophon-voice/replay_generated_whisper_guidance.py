"""Replace the paired neutral recording with a text-generated neutral mel donor."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file
import torch

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_whisper_code_path import selected_pair, warp, warp_grid
from fit_e2_reference_residual import load_frozen_decoder, write_waveform
from fit_paired_whisper_mel import verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_waveform_words import anchors
from training_suite.training.sophon_voice.audit import verify_speech_assets


STRENGTH = .5
MIN_COVERAGE = .5


def run(args):
    receipt = args.donor
    generated = read_manifest(receipt / "mels.json", receipt / "mel-evidence.sha256")
    registration = read_manifest(receipt / "registration.json", receipt / "capture-evidence.sha256")
    catalog = read_pinned(args.oracle / "score-catalog.json", registration["matched_source_catalog_sha256"])
    ctc = read_manifest(receipt / "generated-ctc/summary.json", receipt / "clock-evidence.sha256")
    whisper = read_manifest(receipt / "generated-whisper.json", receipt / "clock-evidence.sha256")
    timings = {"ctc": {row["parent"]: row for row in ctc["rows"]},
               "whisper": {row["id"]: row for row in whisper["rows"]}}
    donors = {row["id"]: row for row in generated["rows"]}
    selection = {row["case"]: row for row in registration["cases"]}
    if (len(donors) != 22 or len(selection) != 42 or timings["ctc"].keys() != donors.keys()
            or timings["whisper"].keys() != donors.keys()):
        raise ValueError("The 22 original neutral generations and 42 frozen references must remain paired")
    short = read_manifest(args.root / "rendered.json", args.root / "render-evidence.sha256")
    long = read_manifest(args.extended / "native.json", args.extended / "native-evidence.sha256")
    assets = read_pinned(args.root / "registration.json", short["registration_sha256"])["assets"]
    if not short["voice_sha256"] == long["voice_sha256"] == generated["voice_sha256"] == assets["voice_sha256"]:
        raise ValueError("The donor and original reconstructions must use the same pinned voice")
    audit = read_pinned(Path(assets["audit"]["path"]), assets["audit"]["sha256"])
    options = SimpleNamespace(upstream=Path(assets["upstream"]), snapshot=Path(assets["model"]), gpu=args.gpu,
                              upstream_revision=assets["revision"], memory_mib=args.memory_mib,
                              seed=registration["seed"])
    verify_speech_assets(options.snapshot, audit)
    _, _, _, hift, *_ = load_frozen_decoder(options)
    marks = anchors(args.root, args.extended, args.ears)
    short_rows = {(row["case"], row["style"]): row for row in short["rows"]}
    long_rows = {(row["pair"], row["role"]): row for row in long["rows"]}
    roots = {"short": args.root, "long": args.extended}
    audio = args.out / "rendered"
    audio.mkdir(mode=0o700)
    proof_dir = args.out / "stock-verify"
    proof_dir.mkdir(mode=0o700)
    seen, rows = set(), []
    with torch.inference_mode():
        for entry in catalog["rows"]:
            item = {key: entry[key] for key in ("id", "pair", "actor", "bank")}
            key, actor = item["id"], item["actor"]
            link = selection[key]
            name = link["donor"]
            source = donors[name]
            a, b = timings["ctc"][name], timings["whisper"][name]
            if not source["waveform_sha256"] == a["hash"] == b["input_sha256"]:
                raise ValueError(f"Generated donor clock identity changed for {name}")
            if link["reference"] != entry["human"]["text"]:
                raise ValueError(f"Frozen donor text changed for {name}")
            seed, refs, (_, directed) = selected_pair(item, short_rows, long_rows, roots)
            if refs["whisper"]["sha256"] != link["directed_stock_sha256"]:
                raise ValueError(f"Original whisper PCM changed for {key}")
            stock = directed["code_only_mel"]
            if actor not in seen:
                torch.cuda.manual_seed(seed)
                pcm, _ = hift.inference(stock, finalize=True)
                reproduced = write_waveform(proof_dir / f"{key}.wav", pcm, stock.shape[-1])
                if reproduced["sha256"] != refs["whisper"]["sha256"]:
                    raise ValueError(f"Original whisper stock replay changed for {key}")
                seen.add(actor)
            shared = supported_words(link["reference"], a, b)
            common = [{**anchor, "neutral": shared[anchor["word_index"]]} for anchor in marks[key]
                      if anchor["word_index"] in shared]
            count = len(words(link["reference"]))
            usable = len(common) >= min(3, count) and len(common) / count >= MIN_COVERAGE
            changed = stock
            if usable:
                neutral = load_file(verified_file(receipt, source["file"], source["sha256"]), device="cuda")["mel"][None]
                warped = warp_grid(neutral.shape[-1], stock.shape[-1], common)
                changed = torch.lerp(stock, warp(neutral, warped), STRENGTH)
            torch.cuda.manual_seed(seed)
            pcm, _ = hift.inference(changed, finalize=True)
            proof = write_waveform(audio / f"{key}-guided.wav", pcm, changed.shape[-1])
            rows.append({**item, "seed": seed, "reference": refs, "donor": name, "generated": usable,
                         "matched_words": len(common), "reference_word_clock_words": count,
                         "arms": {"word_half": {**proof, "file": f"rendered/{proof['file']}"}}})
            if len(rows) == 1:
                write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu,
                                                     "first_sha256": proof["sha256"]})
            print(f"Generated neutral guidance {len(rows)}/42", flush=True)
    write_json(args.out / "rendered.json", {"scope": "Model-generated neutral guidance on the fixed whisper reconstruction",
                                           "rows": rows, "voice_sha256": assets["voice_sha256"],
                                           "registered_selection_sha256": digest(receipt / "registration.json"),
                                           "gpu": args.gpu, "stock_reproduced_exact_actors": sorted(seen),
                                           "used_generated_donor": sum(row["generated"] for row in rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "donor", "oracle", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
