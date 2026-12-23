import csv
from hashlib import sha256
import importlib
from pathlib import Path
import struct
import wave

import pytest


@pytest.fixture
def duplex(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("score_workstation_duplex_gate")


def test_floor_ranking_uses_only_manually_annotated_pairs(duplex):
    torch = pytest.importorskip("torch")
    from fit_duplex_turn_readout import loss_fn

    labels = torch.tensor([1, 0, 2, -1])
    teacher = torch.full((4, 4), .25)
    logits = torch.tensor([[4., 0., 0., 0.], [0., 4., 0., 0.], [0., 0., 4., 0.], [5., 0., 0., 0.]])

    def ranking(scores):
        return (loss_fn(scores, teacher, labels, teacher_weight=.2, ranking_weight=1.)
                - loss_fn(scores, teacher, labels, teacher_weight=.2))

    misordered = logits[[1, 0, 2, 3]]
    assert ranking(logits) < ranking(misordered)
    teacher_only_changed = logits.clone()
    teacher_only_changed[3] = torch.tensor([0., 0., 0., 10.])
    assert torch.allclose(ranking(logits), ranking(teacher_only_changed), atol=1e-6)


def test_deadline_calibration_uses_actual_off_grid_causal_check_times(duplex):
    import numpy as np
    from types import SimpleNamespace
    from fit_duplex_turn_readout import causal_schedule

    labels = np.array([0, 2, 1, 1])
    finished = np.array([.2, .1, .8, .9], dtype=np.float32)
    probabilities = np.column_stack((finished, (1 - finished) / 3, (1 - finished) / 3, (1 - finished) / 3))
    examples = [({"meeting": "cal", "id": str(index), "checkpoint_delay_ms": delay},)
                for index, delay in enumerate((200, 200, 200, 620))]
    _, scores = causal_schedule(probabilities, labels, SimpleNamespace(examples=examples), .01,
                                (200, 350, 500, 800), handoff_deadline_ms=500)
    assert scores["within_pause"]["releases"] == scores["backchannel"]["releases"] == 0
    assert scores["handoff"]["releases"] == 2
    assert scores["handoff"]["releases_by_deadline"] == 1


@pytest.mark.parametrize("model", ["ornith", "prism"])
def test_floor_transfer_uses_causal_window_generation_fence_and_playout(duplex, model):
    spec = duplex.RUNTIMES[f"{model}-matched-duplex.v1"]

    def event(kind, generation, milliseconds, **properties):
        return {spec["name"]: kind, "generation": generation,
                spec["clock"]: milliseconds * duplex.MS // spec["scale"], **properties}

    opening = [event(spec["commit"], 1, 100), event(spec["start"], 1, 300)]
    cut = event("barge_in" if model == "ornith" else "client.playback_aborted", 1, 1300)
    reply = [event(spec["commit"], 3, 1600), event(spec["start"], 3, 1800)]
    if "drain" in spec:
        reply.append(event(spec["drain"], 3, 2390))
    reply.append(event(spec["end"], 3, 2400))
    summary = {"prior_generation": 1, "reply_generation": 3, "error": None,
               "injection_ns": 1000 * duplex.MS, "scheduled_injection_ns": 1000 * duplex.MS}
    audible = [(ms * duplex.MS, offset) for ms, offset in [(950, 0.8), (1330, 1.2), (1880, 1.7)]]

    def observe(rows, *, kind="interrupt", blocks=audible):
        return duplex.observe({"kind": kind}, rows, summary, blocks, 2800 * duplex.MS, spec, 1500)

    normal = observe(opening + [cut] + reply)
    assert normal["legitimate_barge_in"] and normal["appropriate_floor_transfer"]
    assert normal["injection_to_first_floor_event_ms"] == 300
    assert normal["repair_from_s"] == 1.7
    assert observe(opening + [cut] + reply, kind="backchannel")["false_interruption"] is True
    assert observe(opening + [cut] + reply, kind="noise", blocks=audible[1:])["false_interruption"] is None

    delayed = event(cut[spec["name"]], 1, 2501)
    late = observe(opening + [delayed], kind="backchannel")
    assert late["event_timing"] == "late"
    assert late["false_interruption"] is False
    natural_finish = observe(opening + [event(spec["end"], 1, 1280), cut], kind="pause")
    assert natural_finish["false_interruption"] is False

    early_call = event(spec["dispatch"], 3, 1600, name="safe_math_eval")
    violation = observe(opening + [cut, event(spec["start"], 1, 1530), early_call] + reply,
                        blocks=[*audible[:2], (1550 * duplex.MS, 1.4), audible[2]])
    assert violation["generation_bound_stale_starts"] == 1
    assert violation["unattributed_late_virtual_blocks"] == 1
    assert violation["pre_commit_dispatches"] == 1
    assert violation["appropriate_floor_transfer"] is False
    assert violation["post_injection_turns"][0]["tool_calls_observed"] == 1

    missing_reply = observe(opening + [cut, event(spec["commit"], 3, 1600),
                                       event(spec["dispatch"], 3, 1700, name="safe_math_eval"),
                                       event(spec["result"], 3, 1750, status="error"),
                                       event(spec["commit"], 4, 1850),
                                       event(spec["reply"], 4, 1950), event(spec["pcm"], 4, 2000)])
    first_repair, later_turn = missing_reply["post_injection_turns"]
    assert missing_reply["registered_reply_generation"] == 3
    assert first_repair["tool_results_observed"] == 1 and first_repair["commit_to_public_reply_ms"] is None
    assert first_repair["tool_result_status_counts"] == {"error": 1}
    assert later_turn["commit_to_public_reply_ms"] == 100 and later_turn["commit_to_first_pcm_event_ms"] == 150
    assert missing_reply["completed_followup_playback"] is False

    if "drain" in spec:
        incomplete = [row for row in reply if row[spec["name"]] != spec["drain"]]
        assert observe(opening + [cut] + incomplete)["completed_followup_playback"] is False
        drained_before_detection = observe(opening + [
            event(spec["drain"], 1, 1110), event(spec["end"], 1, 1130),
            event(spec["speech_detected"], None, 1400),
        ] + reply)
        assert not drained_before_detection["legitimate_barge_in"]
        assert drained_before_detection["injection_to_anchor_drain_event_ms"] == 110
        assert drained_before_detection["injection_to_client_speech_detection_ms"] == 400


def test_partial_controls_cannot_satisfy_the_false_interruption_gate(duplex):
    rows = [{"group": str(i // 4)} for i in range(80)]
    for row in rows[:4]:
        row["cut"] = False
    pending = duplex.rate(rows, "cut", .05, maximum=True)
    assert pending["possible_final_rate"] == [0.0, .95]
    assert pending["result"] == "pending"
    for row in rows[:5]:
        row["cut"] = True
    failed = duplex.rate(rows, "cut", .05, maximum=True)
    assert failed["numerator_confirmed"] == 5
    assert failed["denominator_registered"] == 80
    assert failed["result"] == "failed"


def test_speaker_audibility_is_bound_to_pcm_not_just_logged_peaks(duplex, tmp_path):
    with wave.open(str(tmp_path / "speaker.wav"), "wb") as speaker:
        speaker.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
        speaker.writeframes(struct.pack("<4h", 0, 199, -32768, 250))
    blocks = [{"read_ns": 10, "pcm_bytes": 4, "peak": 199}, {"read_ns": 20, "pcm_bytes": 4, "peak": 32768}]
    assert duplex.monitor_evidence(tmp_path, blocks, True) == ([(20, 2 / 24_000)], 20)
    blocks[0]["peak"] = 200
    with pytest.raises(ValueError, match="monitor peak differs"):
        duplex.monitor_evidence(tmp_path, blocks, True)


def test_listening_import_rejects_changed_reviewer_audio(duplex, tmp_path):
    clip = tmp_path / "speaker.wav"
    clip.write_bytes(b"frozen audio")
    identity = dict(zip(duplex.REVIEW_BINDING, ("opaque", clip.name, sha256(clip.read_bytes()).hexdigest(),
                    "1.200", "Discuss a lantern", "Switch to the stove", "stove"), strict=True))
    ratings = tmp_path / "ratings.csv"
    with ratings.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=duplex.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({**identity, "grounded_repair": "yes", "spoken_tool_or_control_syntax_events": "0"})
    eligible = {"opaque": identity}
    assert duplex.read_review(ratings, tmp_path, eligible) == {"opaque": {"grounded_repair": True, "syntax_events": 0}}
    clip.write_bytes(b"substituted audio")
    with pytest.raises(ValueError, match="reviewed clip no longer matches"):
        duplex.read_review(ratings, tmp_path, eligible)
