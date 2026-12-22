from itertools import chain, repeat

import pytest

from training_suite.sophon_vad import SophonVoiceBoundaries


def test_resumed_speech_invalidates_the_draft_until_a_new_commit():
    predictions = chain(repeat(0.9, 8), repeat(0.05, 7), repeat(0.9, 5), repeat(0.05))
    buffered = 0

    def score(pcm):
        nonlocal buffered
        frames, buffered = divmod(buffered + len(pcm) // 2, 512)
        return [next(predictions) for _ in range(frames)]

    states = []
    detector = SophonVoiceBoundaries(score, on_speech_state=states.append)
    events = [event for sequence in range(70) for event in detector.feed(sequence, bytes(640))]
    assert [event.kind for event in events] == ["speech_started", "draft", "speech_resumed", "draft", "commit"]
    assert states == [True, False]
    assert events[1].through_seq < events[3].through_seq == events[4].through_seq
    assert events[3].detected_at_seq < events[4].detected_at_seq
    assert all(event.through_seq <= event.detected_at_seq for event in events if event.through_seq is not None)


def test_short_voiced_bursts_do_not_commit():
    predictions = iter([0.99] * 2 + [0.1] * 30)
    samples = 0

    def score(pcm):
        nonlocal samples
        frames, samples = divmod(samples + len(pcm) // 2, 512)
        return [next(predictions) for _ in range(frames)]

    detector = SophonVoiceBoundaries(score)
    assert not [event for sequence in range(48) for event in detector.feed(sequence, bytes(640))]


def test_adaptive_hold_scores_the_last_voiced_prefix_and_allows_revision():
    predictions = chain(repeat(0.9, 60), repeat(0.05, 21), repeat(0.9, 12), repeat(0.05))
    buffered = 0
    prefixes = []

    def score(pcm):
        nonlocal buffered
        frames, buffered = divmod(buffered + len(pcm) // 2, 512)
        return [next(predictions) for _ in range(frames)]

    def hold(prefix):
        prefixes.append(prefix)
        return len(prefixes) == 1

    detector = SophonVoiceBoundaries(score, hold_decision=hold)
    events = [event for sequence in range(190) for event in detector.feed(sequence, bytes(640))]
    assert prefixes == [(1., 1., 1.), (1., .4, .65)]
    assert [event.kind for event in events] == ["speech_started", "draft", "speech_resumed", "draft", "commit"]
    assert events[4].through_seq == events[3].through_seq > events[1].through_seq
    assert 500 <= (events[4].detected_at_seq - events[4].through_seq) * 20 <= 540


def test_detector_checks_sequence_and_model_output():
    detector = SophonVoiceBoundaries(lambda _: [1.5])
    with pytest.raises(ValueError, match="contiguous"):
        detector.feed(1, bytes(640))
    with pytest.raises(ValueError, match="outside"):
        detector.feed(0, bytes(640))


def test_early_speculation_does_not_discard_short_spoken_turns():
    predictions = chain(repeat(0.9, 6), repeat(0.05))
    buffered = 0

    def score(pcm):
        nonlocal buffered
        frames, buffered = divmod(buffered + len(pcm) // 2, 512)
        return [next(predictions) for _ in range(frames)]

    detector = SophonVoiceBoundaries(score, start_ms=128, draft_silence_ms=64,
                                     commit_silence_ms=512, min_draft_speech_ms=320)
    events = [event for sequence in range(50) for event in detector.feed(sequence, bytes(640))]
    assert [event.kind for event in events] == ["speech_started", "draft", "commit"]
    assert events[-2].detected_at_seq == events[-1].detected_at_seq
