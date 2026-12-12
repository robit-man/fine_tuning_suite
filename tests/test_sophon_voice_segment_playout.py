import importlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest


def test_playout_measurement_uses_committed_numbers_after_discarded_drafts(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_playout")

    def event(name, generation, milliseconds):
        return {"type": name, "generation": generation, "monotonic_ns": milliseconds * 1_000_000}

    rows = [
        event("input.staged", 1, 2),
        event("client.speech_detected", None, 3),
        event("input.committed", 3, 8),
        event("client.first_pcm_received", 3, 12),
        event("client.playback_opened", 3, 20),
        event("client.speech_detected", None, 50),
        event("client.playback_aborted", 3, 54),
        event("input.committed", 7, 115),
        event("client.first_pcm_received", 7, 119),
        event("client.playback_opened", 7, 130),
        event("playback.acknowledged", 7, 170),
    ]
    monitor = [{"received_ns": ms * 1_000_000, "rms": rms}
               for ms, rms in [(10, 0), (26, 400), (53, 120), (71, 0), (137, 420)]]
    result = audit.metric(rows, monitor, 40_000_000, [{"number": 1, "cancelled": True}])
    assert result["first_generation"] == 3
    assert result["replacement_generation"] == 7
    assert result["first_pcm_to_monitor_ms"] == 14
    assert result["vad_to_abort_ms"] == 4
    assert result["old_monitor_after_vad_ms"] == 3
    assert result["replacement_playback_ack"]
    assert not result["first_playback_ack"]


def test_gateway_script_check_ignores_only_supported_vocal_cues(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_gateway")
    assert audit.contains_words("The [breath] <strong>lantern</strong> is on.", "The lantern is on.")
    assert audit.spoken_words("The trip is on. The lantern is <strong>on</strong>.") != audit.spoken_words("The lantern is on.")
    assert not audit.contains_words("The <think>lantern</think> is on.", "The lantern is on.")
    assert not audit.contains_words("The lantern is lit.", "The lantern is on.")


def test_import_caller_preserves_original_media_and_registered_subset(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_gateway")
    plan = root / "experiments/sophon-voice/quoted_role_gateway_panel.json"
    registered = audit.registered_requests(json.loads(plan.read_text()))
    first, second = "green-marker-perform", "interrupt-green-marker-perform"
    sources = {}
    for key, rate in ((first, 48000), (second, 16000)):
        path = tmp_path / f"{key}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x10\x01" * rate)
        sources[key] = {"file": path.name, "sha256": audit.digest(path)}
    manifest = tmp_path / "source.json"
    audit.write_json(manifest, {"caller_voice": "caller-01", "recordings": sources})
    output = tmp_path / "imported"
    args = SimpleNamespace(plan=plan, plan_sha256=audit.digest(plan), recordings=manifest,
                           recordings_sha256=audit.digest(manifest), out=output)
    audit.import_caller(args)
    subset = output / "input-plan.json"
    assert audit.registered_requests(json.loads(subset.read_text())) == {
        key: registered[key] for key in (first, second)
    }
    manifest = output / "manifest.json"
    caller, pcm = audit.read_inputs(SimpleNamespace(inputs=manifest, inputs_sha256=audit.digest(manifest),
                                                    plan_sha256=audit.digest(subset)),
                                    {key: registered[key] for key in (first, second)})
    assert caller["caller_voice"] == "caller-01"
    assert caller["original_plan_sha256"] == args.plan_sha256
    for key in (first, second):
        assert (output / f"{key}.wav").read_bytes() == (tmp_path / f"{key}.wav").read_bytes()
        assert len(pcm[key]) == 32000
    assert pcm[second] == b"\x10\x01" * 16000

    (tmp_path / f"{second}.wav").write_bytes(b"tampered")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="caller WAV digest changed"):
        audit.import_caller(SimpleNamespace(**(vars(args) | {"out": failed})))
    assert not failed.exists()


def test_checkpoint_gateway_pairs_inputs_and_keeps_feedback_out_of_word_scores(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/phosphor-prism"))
    monkeypatch.syspath_prepend(str(root / "experiments/sophon-voice"))
    audit = importlib.import_module("audit_segment_gateway")
    plan = root / "experiments/sophon-voice/quoted_role_gateway_panel.json"
    registered = audit.registered_requests(json.loads(plan.read_text()))
    assert len(registered) == 12
    audio = {}
    for index, identifier in enumerate(registered):
        pcm = tmp_path / f"{identifier}.pcm"
        pcm.write_bytes(index.to_bytes(2, "little"))
        audio[identifier] = {"input_sha256": audit.digest(pcm)}
    manifest = tmp_path / "manifest.json"
    audit.write_json(manifest, {"plan_sha256": audit.digest(plan), "audio": audio})
    lexical = tmp_path / "caller-screen.json"
    lexical_rows = [{"id": key, "registered_words": text, "heard_words": text, "exact": True,
                     "source_pcm_sha256": audio[key]["input_sha256"]} for key, text in registered.items()]
    screen = {"plan_sha256": audit.digest(plan), "input_manifest_sha256": audit.digest(manifest), "rows": lexical_rows}
    audit.write_json(lexical, screen)

    calls = []

    def drive(config, directory, first, second, delay, _source, _sink):
        calls.append((config.url, config.token, first, second, delay))
        (directory / "monitor.wav").write_bytes(b"fixture monitor")
        return [], [], None, "fixture did not play audio"

    monkeypatch.setattr(audit, "drive", drive)
    monkeypatch.setattr(audit, "isolated_replay_sinks", lambda: nullcontext(("source", "sink")))
    parent, candidate = "ws://127.0.0.1:1/acoustic", "ws://127.0.0.1:2/acoustic"

    def pin(name, data):
        path = tmp_path / name
        audit.write_json(path, data)
        return {"file": name, "sha256": audit.digest(path)}

    shared = {"model": "model", "connector": "connector", "donor_config": "donor"}
    parent_profile = pin("parent.json", shared | {"qwen4": {"adapter": {"sha256": "parent"}}})
    candidate_profile = pin("candidate.json", shared | {"qwen4": {"adapter": {"sha256": "candidate"}}})
    selection = pin("selection.json", {"parent_profile_sha256": parent_profile["sha256"], "adapter_sha256": "candidate",
                                       "completed_fit": {"adapter_sha256": "candidate"}})
    parent_ready = pin("parent-ready.json", {"url": parent, "status": "ready", "native_attention_adapter_sha256": "parent"})
    candidate_ready = pin("candidate-ready.json", {"url": candidate, "status": "ready",
                                                   "native_attention_adapter_sha256": "candidate"})
    proof = pin("comparison.json", {"selection": selection, "fit_profile": parent_profile,
                                    "parent": {"profile": parent_profile, "ready": parent_ready},
                                    "candidate": {"profile": candidate_profile, "ready": candidate_ready}})
    capture = tmp_path / "capture"
    args = SimpleNamespace(plan=plan, plan_sha256=audit.digest(plan), inputs=manifest,
                           inputs_sha256=audit.digest(manifest), worker_events=tmp_path / "worker.jsonl",
                           out=capture, client_python=None, deployed_suite=None, vad=None, response_timeout=85,
                           gateway=parent, candidate_gateway=candidate, token="parent", candidate_token="candidate",
                           checkpoint_proof=tmp_path / proof["file"], checkpoint_proof_sha256=proof["sha256"],
                           caller_screen=lexical, caller_screen_sha256=audit.digest(lexical))
    with pytest.raises(ValueError, match="did not load the registered response adapter"):
        audit.capture(SimpleNamespace(**(vars(args) | {"candidate_gateway": "ws://127.0.0.1:3/acoustic"})))
    missed = tmp_path / "missed-caller-screen.json"
    audit.write_json(missed, {**screen, "rows": [{**lexical_rows[0], "exact": False}, *lexical_rows[1:]]})
    with pytest.raises(ValueError, match="caller word screen did not qualify"):
        audit.capture(SimpleNamespace(**(vars(args) | {"caller_screen": missed, "caller_screen_sha256": audit.digest(missed)})))
    audit.capture(args)
    assert len(calls) == 24
    for first, second in zip(calls[::2], calls[1::2], strict=True):
        assert {(first[0], first[1]), (second[0], second[1])} == {(parent, "parent"), (candidate, "candidate")}
        assert first[2:] == second[2:]
    assert sum(row[-1] is not None for row in calls) == 8
    assert len({row[-2] for row in calls if row[-1] is not None}) == 4

    capture_path = capture / "summary.json"
    capture_sha = audit.digest(capture_path)
    receipt = json.loads(capture_path.read_text())
    assert receipt["checkpoint_identity"]["adapters"] == {"parent": "parent", "candidate": "candidate"}
    assert receipt["caller_screen_sha256"] == audit.digest(lexical)
    attempts = receipt["attempts"]
    assert sum(row["role"] == "feedback" and row["expected_word_sequence_present"] is None for row in attempts) == 8
    review, recognition = tmp_path / "review.json", tmp_path / "recognition.json"
    audit.write_json(review, {"capture_sha256": capture_sha, "review": []})
    audit.write_json(recognition, {"capture_sha256": capture_sha, "rows": []})
    report = tmp_path / "report.json"
    audit.presentation(SimpleNamespace(plan=plan, plan_sha256=audit.digest(plan), capture=capture_path,
                                       capture_sha256=capture_sha, inputs=review, inputs_sha256=audit.digest(review),
                                       recognition=recognition, recognition_sha256=audit.digest(recognition), out=report))
    published = json.loads(report.read_text())
    assert published["arms"] == {"baseline": "Parent", "candidate": "Selected checkpoint"}
    assert [metric["baseline"]["denominator"] for metric in published["metrics"]] == [8] * 6 + [12, 4]
    assert all(metric["candidate"]["value"] == 0 for metric in published["metrics"])
