import json
import wave
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def write_json(path, data):
    path.write_text(json.dumps(data))
    return {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def physical_fixture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from score_physical_latency import SCHEMA, score

    gates = ROOT / "CONVERSATION_GATES.json"
    model = "phosphor-prism-qwen4-35b-a3b"
    configuration = write_json(tmp_path / "configuration.json", {"model": model, "native_thinking": True})
    recording = tmp_path / "observer.wav"
    with wave.open(str(recording), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 8000 * 360)
    audio_ref = {"path": recording.name, "sha256": sha256(recording.read_bytes()).hexdigest()}
    calibration_path = tmp_path / "calibration.json"
    calibration = {
        "route": {"kind": "physical_acoustic", "input_device": "fixture microphone",
                  "output_device": "fixture speaker", "observer_device": "fixture observer"},
        "clock": "CLOCK_MONOTONIC", "max_alignment_error_ns": 0,
        "sample_zero_monotonic_ns": 0, "recording_sha256": audio_ref["sha256"],
    }
    session = {"calibration": write_json(calibration_path, calibration), "recording": audio_ref}
    kinds = ["warm_no_tool"] * 100 + ["interruption"] * 80
    cases, attempts, events = [], [], []
    for index, kind in enumerate(kinds):
        identity = f"case-{index}"
        offset = index * 16_000
        if kind == "warm_no_tool":
            samples = {"caller_speech_end": offset + 400, "reply_first_audible": offset + 4000}
        else:
            samples = {"caller_interruption_onset": offset + 6400,
                       "prior_speaker_audible_before_interruption": offset + 6300,
                       "prior_speaker_last_audible": offset + 7600}
        events.append({"type": "input.committed", "generation": index, "monotonic_ns": (offset + 800) * 125_000})
        cases.append({"id": identity, "kind": kind})
        attempts.append({"case": identity, "generation": index, "session": "run", "outcome": "observed",
                         "observation_end_sample": offset + 12_000, "acoustic_samples": samples})
    trace = write_json(tmp_path / "client.json", events)
    for row in attempts:
        row["client_events"] = trace
    registration_path = tmp_path / "registration.json"
    registration = write_json(registration_path, {"schema": SCHEMA, "model": model, "configuration": configuration,
                                                   "gates_sha256": sha256(gates.read_bytes()).hexdigest(), "cases": cases})
    capture_path = tmp_path / "capture.json"
    capture = {"schema": SCHEMA, "registration_sha256": registration["sha256"],
               "configuration_sha256": configuration["sha256"], "sessions": {"run": session}, "attempts": attempts}

    def run():
        write_json(capture_path, capture)
        return score(registration_path, capture_path, gates)

    return run, capture, calibration, calibration_path


def test_physical_latency_counts_misses_and_keeps_registered_denominators(physical_fixture):
    run, capture, _, _ = physical_fixture
    report = run()
    assert report["gate"] == "passed"
    assert report["metrics"]["warm_commit_to_first_audible_p95"]["latency_bounds_ms"] == [400, 400]
    assert report["metrics"]["interruption_to_last_prior_audible_p95"]["latency_bounds_ms"] == [150, 150]
    assert report["rows"][0]["user_end_to_first_audible_ns"] == (450_000_000, 450_000_000)

    removed = capture["attempts"].pop(0)
    partial = run()
    assert partial["gate"] == "pending"
    assert partial["metrics"]["warm_commit_to_first_audible_p95"]["registered"] == 100
    capture["attempts"].insert(0, removed)

    for row in capture["attempts"][:6]:
        row["outcome"] = "deadline"
        del row["acoustic_samples"]["reply_first_audible"]
    report = run()
    assert report["gate"] == "failed"
    assert report["outcomes"]["deadline"] == 6
    slow = report["metrics"]["warm_commit_to_first_audible_p95"]
    assert slow["latency_bounds_ms"][0] > 900 and slow["latency_bounds_ms"][1] is None


def test_physical_latency_propagates_calibration_and_rejects_reused_evidence(physical_fixture):
    run, capture, calibration, calibration_path = physical_fixture
    calibration["max_alignment_error_ns"] = 1_000_000
    capture["sessions"]["run"]["calibration"] = write_json(calibration_path, calibration)
    report = run()
    assert report["gate"] == "pending"
    assert report["metrics"]["interruption_to_last_prior_audible_p95"]["latency_bounds_ms"] == [148, 152]

    original_generation = capture["attempts"][1]["generation"]
    capture["attempts"][1]["generation"] = capture["attempts"][0]["generation"]
    with pytest.raises(ValueError, match="reuse one committed response"):
        run()
    capture["attempts"][1]["generation"] = original_generation

    calibration["route"]["kind"] = "virtual"
    capture["sessions"]["run"]["calibration"] = write_json(calibration_path, calibration)
    with pytest.raises(ValueError, match="physical audio"):
        run()


def test_physical_latency_uses_relative_server_time_only_with_a_shared_clock(physical_fixture):
    run, capture, calibration, calibration_path = physical_fixture
    attempt = capture["attempts"][0]
    attempt["server_events"] = write_json(calibration_path.with_name("server.json"), [
        {"generation": 0, "type": "trace.turn.timing", "phase": "first_nonzero_pcm", "monotonic_ns": 130_000_000},
    ])
    legacy = run()["rows"][0]
    assert legacy["server_pcm_clock"] == "unverified"
    assert "commit_to_first_server_pcm_ns" not in legacy
    calibration["clock_id"] = "egg-boot"
    capture["sessions"]["run"]["calibration"] = write_json(calibration_path, calibration)
    for row in capture["attempts"]:
        row["client_clock_id"] = "egg-boot"

    attempt["server_clock_id"] = "workstation-boot"
    remote = run()["rows"][0]
    assert remote["server_pcm_clock"] == "separate"
    assert "commit_to_first_server_pcm_ns" not in remote
    assert remote["latency_ns"] == legacy["latency_ns"]

    attempt["server_clock_id"] = "egg-boot"
    assert run()["rows"][0]["commit_to_first_server_pcm_ns"] == 30_000_000

    attempt["client_clock_id"] = "workstation-boot"
    with pytest.raises(ValueError, match="share a monotonic clock ID"):
        run()
