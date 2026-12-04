"""Extract independent audio and tool evidence from frozen synthetic teacher captures."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from score_duplex_v3_audio import atomic_json, digest, transcribe

from training_suite.datasets.sophon_tool_trajectories import RejectedReceipt, read_turns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "capture", "recognizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--recognizer-sha256", required=True)
    args = parser.parse_args()

    manifest = args.fixtures / "manifest.json"
    if digest(manifest) != args.manifest_sha256 or digest(args.recognizer / "model.bin") != args.recognizer_sha256:
        raise ValueError("teacher fixture or recognizer differs from the frozen identity")
    planned = json.loads(manifest.read_text(encoding="utf-8"))
    if planned["schema"] != "robit.sophon-synthetic-teacher-requests.v1" or args.out.exists():
        raise ValueError("expected the synthetic teacher fixture and a fresh review path")

    from faster_whisper import WhisperModel

    decoder = WhisperModel(str(args.recognizer), device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
    rows = []
    for fixture in planned["rows"]:
        case = fixture["id"]
        source = args.fixtures / fixture["audio_path"]
        scenario = args.fixtures / fixture["scenario_path"]
        if digest(source) != fixture["audio_sha256"] or digest(scenario) != fixture["scenario_sha256"]:
            raise ValueError(f"synthetic teacher fixture changed for {case}")
        source_tool = json.loads(scenario.read_text(encoding="utf-8"))
        trace = args.capture / f"{case}.json"
        captured = json.loads(trace.read_text(encoding="utf-8"))
        if (captured["fixture_sha256"] != fixture["audio_sha256"] or captured["tool_definitions"] != source_tool["tools"]
                or captured["tool_result_fixture"] != source_tool["result"]):
            raise ValueError(f"live capture no longer matches its fixture for {case}")

        row = {
            "case": case, "trace_sha256": digest(trace), "source_wav_sha256": fixture["audio_sha256"],
            "user_reference": fixture["transcript"], "expected_tool": source_tool["expected_name"],
            "expected_arguments": source_tool["expected_arguments"], "expected_result": source_tool["result"],
            "observed_calls": captured["calls"], "result_accepted_ms": captured["result_accepted_ms"],
        }
        if len(captured["calls"]) == 1:
            try:
                preface, answer, evidence = read_turns(captured, captured["calls"][0])
            except RejectedReceipt as exc:
                row["turn_evidence"] = str(exc)
            else:
                row.update(preface=preface, answer=answer, turn_evidence=evidence)
        if "received_audio" in captured:
            wav = args.capture / f"{case}.wav"
            wav_sha = digest(wav)
            if wav_sha != captured["received_audio"]["wav_sha256"]:
                raise ValueError(f"captured waveform changed for {case}")
            recognized = transcribe(decoder, wav)
            row["audio"] = {"wav_sha256": wav_sha, "transcript": "".join(word["text"] for word in recognized).strip()}
        rows.append(row)

    atomic_json(args.out, {
        "schema": "robit.sophon-synthetic-teacher-review-evidence.v1", "manifest_sha256": args.manifest_sha256,
        "recognizer_revision": args.recognizer.name, "recognizer_sha256": args.recognizer_sha256,
        "recognizer_engine": {name: version(name) for name in ("faster-whisper", "ctranslate2", "onnxruntime")},
        "capture_rows": len(rows), "rows": rows,
    })


if __name__ == "__main__":
    main()
