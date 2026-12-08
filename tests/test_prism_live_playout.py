import importlib
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    return importlib.import_module("audit_prism_live_playout").audit


def milestone(kind, generation, ms, **details):
    return {"type": kind, "generation": generation, "monotonic_ns": ms * 1_000_000, **details}


def test_live_audit_keeps_cancelled_commits_and_excludes_precommit_compute(audit):
    client = [
        {"type": "client.audio_route", "source": "mic", "sink": "speaker"},
        {"type": "client.trace_session", "session": "local"},
        milestone("input.committed", 1, 110), milestone("response.text.final", 1, 180),
        milestone("client.first_pcm_received", 1, 206), milestone("client.playback_opened", 1, 218),
        milestone("playback.acknowledged", 1, 252),
        milestone("input.committed", 2, 310), milestone("response.cancel", 2, 348),
    ]
    marks = {
        1: {"staged": 50, "encode_start": 60, "encode_end": 65, "model_start": 80, "committed": 100,
            "reply_ready": 179, "first_reply": 180, "first_nonzero_pcm": 204},
        2: {"committed": 300, "model_start": 315},
        3: {"committed": 400},
    }
    server = {generation: {phase: ms * 1_000_000 for phase, ms in row.items()} for generation, row in marks.items()}
    result = audit(client, ({"local": server, "other": {2: {"committed": 100}}}, {}))

    assert result["committed"] == 2
    assert result["server_commits_without_client_ack"] == [3]
    assert result["outcomes"] == {"playback_acknowledged": 1, "cancelled_before_pcm": 1}
    assert result["model_started_before_commit"] == 1
    assert result["player_opened_under_3_seconds"] == 1
    played, cancelled = result["generations"]
    assert played["model_to_validated_reply_ms"] == 99
    assert played["post_commit_model_to_validated_reply_ms"] == 79
    assert played["post_commit_model_fraction_to_first_server_pcm"] == pytest.approx(79 / 104)
    assert played["pcm_received_to_player_open_ms"] == 12
    assert cancelled["commit_ack_to_pcm_received_ms"] is None


def test_live_audit_rejects_duplicate_commit_ack(audit):
    commit = milestone("input.committed", 1, 10)
    with pytest.raises(ValueError, match="duplicate input.committed"):
        audit([commit, commit], ({}, {}))
