"""Calibrate native emphasis strength from matched human and rendered word contrasts."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.evals.transcription import word_error_rate


SAMPLE_RATE = 24_000
MIN_POSTERIOR = .70
METRICS = ("word_seconds", "relative_rms_db")
MIN_SCALE = {"word_seconds": .02, "relative_rms_db": 1.0}


def local_word_observation(folder, row, context, target_offset):
    spans = row["word_spans"]
    decoded = [span["word"] for span in spans]
    starts = [index for index in range(len(decoded) - len(context) + 1)
              if decoded[index:index + len(context)] == context]
    if len(starts) != 1:
        return None
    neighborhood = spans[starts[0]:starts[0] + len(context)]
    if any(span["posterior_mean"] < MIN_POSTERIOR for span in neighborhood):
        return None
    audio_path = folder / row["file"]
    if digest(audio_path) != row["hash"]:
        raise ValueError(f"recognition source changed: {audio_path}")
    audio, rate = soundfile.read(audio_path, dtype="float64")
    if rate != SAMPLE_RATE or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"expected finite 24 kHz mono audio: {audio_path}")
    energies = []
    for span in neighborhood:
        start, end = [round(span[key] * rate) for key in ("start_s", "end_s")]
        if not 0 <= start < end <= len(audio):
            raise ValueError(f"word offset outside the recorded audio: {audio_path}")
        energies.append(float(np.mean(np.square(audio[start:end]))))
    target = neighborhood[target_offset]
    adjacent_rms = median(energy for i, energy in enumerate(energies) if i != target_offset)
    return {"word_seconds": target["end_s"] - target["start_s"],
            "relative_rms_db": float(10 * np.log10(max(energies[target_offset], 1e-12)
                                                     / max(adjacent_rms, 1e-12)))}


def differences(marked, plain):
    if marked is None or plain is None:
        return None
    return {name: marked[name] - plain[name] for name in METRICS}


def load_clock(folder, pin):
    path = folder / "recognition/summary.json"
    payload = read_pinned(path, pin)
    rows = {row["parent"]: row for row in payload["rows"]}
    if len(rows) != len(payload["rows"]):
        raise ValueError(f"non-unique timing observations: {path}")
    return rows


def qualify_capture(run, arm, plan, panel, pins):
    folder = run / f"audio-{arm}"
    summary = read_pinned(folder / "summary.json", pins["waveforms"][arm])
    source = json.loads((folder / "source.json").read_text())
    if (summary["completed"] != len(panel) or summary["replay_exact"] != len(panel)
            or source["panel_sha256"] != plan["panel_sha256"]
            or [[row["id"], row["language"], row["tagged_text"]] for row in summary["rows"]] != panel):
        raise ValueError(f"incomplete matched native capture: {arm}")
    return {row["id"]: row for row in summary["rows"]}, source


def fit(args):
    run = args.run
    contract = read_pinned(run / "contract.json", args.contract_sha256)
    panel = read_pinned(run / "panel.json", contract["panel_sha256"])
    pins = read_pinned(run / "score-inputs.json", args.inputs_sha256)
    gains = contract["native_gain_values"]
    human_folder = args.receipt / "emphasis-clock"
    human = load_clock(human_folder, pins["human_clock"])
    capture_clocks = {"emphasis-stock": "emphasis-native-clock",
                      "expanded-emphasis-stock": "expanded-emphasis-clock"}
    neutral_clocks = {key: load_clock(args.receipt / folder, pins["neutral_clocks"][key])
                      for key, folder in capture_clocks.items()}
    recognized = load_clock(run, pins["sweep_clock"])
    captures = {arm: qualify_capture(run, arm, contract, panel, pins) for arm in gains}
    sources = [source for _, source in captures.values()]
    if any(source != sources[0] for source in sources[1:]):
        raise ValueError("voice or native capture settings vary between strength arms")
    links = contract["case_links"]
    controls = set(case[0] for case in panel) - links.keys()
    if len(links) != contract["training_cases"] or len(controls) != contract["preservation_controls"]:
        raise ValueError("unexpected native strength fold size")
    plain_exact = {arm: all(rows[case]["waveform_sha256"] == captures["stock"][0][case]["waveform_sha256"]
                           for case in controls) for arm, (rows, _) in captures.items()}
    cases = []
    for case, _, tagged in panel:
        if case not in links:
            continue
        link = links[case]
        reference = words(re.sub(r"</?strong>", "", tagged))
        indices = link["word_indices"]
        if link["split"] != "train" or len(indices) != 1:
            raise ValueError("calibration requires registered single-word training examples")
        cue_index = indices[0]
        offset = min(cue_index, 1)
        context = link["matched_context"]
        if context != reference[cue_index - offset:cue_index + 2] or len(context) < 2:
            raise ValueError(f"recorded target disagrees with the tagged word: {case}")
        human_obs = [local_word_observation(human_folder, human[link[key]], context, offset)
                     for key in ("directed", "neutral")]
        native = link["native"]["neutral"]
        neutral_folder = args.receipt / capture_clocks[native["capture"]]
        neutral_row = neutral_clocks[native["capture"]][native["id"]]
        neutral = local_word_observation(neutral_folder, neutral_row, context, offset)
        arms = {}
        for arm, (rows, _) in captures.items():
            row = recognized[f"{arm}/{case}"]
            if row["hash"] != rows[case]["waveform_sha256"]:
                raise ValueError(f"score and waveform differ: {arm}/{case}")
            emitted = local_word_observation(run, row, context, offset)
            actual = " ".join(words(row["decoded"]))
            error = round(word_error_rate(" ".join(reference), actual) * len(re.findall(r"\w+", " ".join(reference))))
            arms[arm] = {"word_edits": error, "contrast": differences(emitted, neutral)}
        cases.append({"case": case, "human_contrast": differences(*human_obs), "arms": arms})
    matched = [case for case in cases if case["human_contrast"] is not None and
               all(arm["contrast"] is not None for arm in case["arms"].values())]
    scale = {name: max(MIN_SCALE[name], median(abs(case["human_contrast"][name]) for case in matched))
             for name in METRICS} if matched else None
    measures = {}
    for arm, gain in gains.items():
        errors = {name: median(abs(case["arms"][arm]["contrast"][name] - case["human_contrast"][name])
                               for case in matched) for name in METRICS} if matched else None
        measures[arm] = {"native_gain": gain, "plain_pcm_exact": plain_exact[arm],
                         "word_edits": sum(case["arms"][arm]["word_edits"] for case in cases),
                         "local_matches": sum(case["arms"][arm]["contrast"] is not None for case in cases),
                         "median_absolute_error": errors,
                         "loss": sum(errors[name] / scale[name] for name in METRICS) if scale else None}
    stock = measures["stock"]
    eligible = [arm for arm, row in measures.items() if row["plain_pcm_exact"] and row["loss"] is not None
                and row["word_edits"] <= stock["word_edits"] and row["local_matches"] >= stock["local_matches"]]
    selected = min(eligible, key=lambda arm: (measures[arm]["loss"], arm != "stock")) if eligible else None
    write_json(args.out, {
        "scope": "Training-fold native emphasis gain calibration from independently located emitted words",
        "contract_sha256": args.contract_sha256, "score_inputs_sha256": args.inputs_sha256,
        "training_cases": len(cases), "comparable_cases": len(matched), "loss_scale": scale,
        "measures": measures, "selected_arm": selected, "selected_gain": gains.get(selected), "rows": cases,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    fit(parser.parse_args())
