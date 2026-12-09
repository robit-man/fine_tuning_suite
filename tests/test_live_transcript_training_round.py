import json

from training_suite import live_transcript


def test_training_round_keeps_messages_and_drops_tensors(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TRAINING_TRACE_DIR", str(tmp_path))
    messages = [{"role": "user", "content": "hi", "_projected_audio": object()},
                {"role": "tool", "content": json.dumps({"status": "ok", "data": {"screenshot": {"path": "/s.png"}}})}]
    live_transcript.training_round(messages, tools=[{"type": "function"}], audio_index=0, raw="<think></think>ok",
                                   finished=True)
    row = json.loads((tmp_path / "rounds.jsonl").read_text())
    assert row["messages"][0] == {"role": "user", "content": "hi"}
    assert "/s.png" in row["messages"][1]["content"] and row["raw"].endswith("ok") and row["audio_index"] == 0


def test_training_round_is_off_without_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOSPHOR_TRAINING_TRACE_DIR", raising=False)
    live_transcript.training_round([], tools=None, audio_index=None, raw="", finished=True)
    assert not any(tmp_path.iterdir())
