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


def test_native_timing_stages_during_a_short_pause_and_fences_resumed_speech():
    class Gate:
        def append(self, *_):
            pass

        def begin(self, *_):
            pass

        def resume(self):
            pass

        def observe(self, seq, silence, voiced):
            self.ready_now = silence >= 200

        def ready(self, *_):
            return self.ready_now

    detector = SophonVoiceBoundaries.native_timing(Gate())
    voiced = (1600).to_bytes(2, "little") * 320
    frames = [voiced] * 15 + [bytes(640)] * 3 + [voiced] * 7 + [bytes(640)] * 10
    events = [event for seq, frame in enumerate(frames) for event in detector.feed(seq, frame)]
    assert [(event.kind, event.detected_at_seq) for event in events] == [
        ("speech_started", 4), ("draft", 17), ("speech_resumed", 18), ("draft", 27), ("commit", 34),
    ]
    assert events[-1].through_seq == events[-2].through_seq == 24
    with pytest.raises(ValueError, match="requires a learned turn gate"):
        SophonVoiceBoundaries.native_timing(None)


def test_native_activity_ignores_noise_spikes_without_losing_the_capture_clock():
    class Gate:
        def append(self, *_):
            pass

        def begin(self, *_):
            pass

        def resume(self):
            pass

        def observe(self, seq, silence, voiced):
            self.ready_now = silence >= 200

        def ready(self, *_):
            return self.ready_now

    # The 32 ms detector returns no new observation on some 20 ms frames.
    scores = iter([0.01] * 12 + [0.97] * 13 + [0.02] * 12)
    buffered = 0

    def activity(pcm):
        nonlocal buffered
        count, buffered = divmod(buffered + len(pcm) // 2, 512)
        return [next(scores) for _ in range(count)]

    detector = SophonVoiceBoundaries.native_timing(Gate(), speech_activity=activity)
    spike = (1600).to_bytes(2, "little") * 320
    events = [event for seq in range(56) for event in detector.feed(seq, spike)]
    assert [event.kind for event in events] == ["speech_started", "draft", "commit"]
    assert events[0].detected_at_seq == 24
    assert events[-1].through_seq == events[-2].through_seq == 40
    assert not detector.has_pending_speech


def test_native_question_uses_only_the_recent_delivered_reply():
    from training_suite.sophon_original_turn import original_question

    question, choices = original_question("<|audio|>", 2)
    recent = "a" * 298 + " b"
    contextual, order = original_question("<|audio|>", 2, "earlier " + "a" * 298 + "  \n b")
    assert contextual == f'The assistant had just said: "{recent}"\n\n' + question
    assert order == choices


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


@pytest.mark.parametrize("ready, minimum, maximum", [(True, 180, 260), (False, 1980, 2060)])
def test_learned_endpoint_releases_early_or_has_a_bounded_silent_fallback(ready, minimum, maximum):
    predictions = chain(repeat(.9, 25), repeat(.05))
    buffered = 0

    def score(pcm):
        nonlocal buffered
        frames, buffered = divmod(buffered + len(pcm) // 2, 512)
        return [next(predictions) for _ in range(frames)]

    class Gate:
        def append(self, *_):
            pass

        def begin(self, *_):
            pass

        def resume(self):
            pass

        def observe(self, seq, silence, voiced):
            pass

        def ready(self, *_):
            return ready

    detector = SophonVoiceBoundaries(score, start_ms=128, draft_silence_ms=64, min_draft_speech_ms=320,
                                     learned_turn_gate=Gate())
    events = [event for seq in range(170) for event in detector.feed(seq, bytes(640))]
    assert [event.kind for event in events] == ["speech_started", "draft", "commit"]
    delay = (events[2].detected_at_seq - events[2].through_seq) * 20
    assert minimum <= delay <= maximum


def test_learned_gate_does_not_release_an_earlier_acoustic_prefix():
    from threading import Event
    from time import monotonic, sleep
    from training_suite.sophon_duplex_policy import DuplexTurnGate

    entered, release = Event(), Event()

    class Scorer:
        threshold = .5

        def __call__(self, pcm):
            entered.set()
            release.wait(1)
            return {"finished": .99, "backchannel": 0.}

    gate = DuplexTurnGate(Scorer())
    for seq in range(25):
        gate.append(seq, bytes(640))
    gate.begin(0)
    gate.observe(24, 220, 400)
    assert entered.wait(1)
    gate.resume()
    release.set()
    deadline = monotonic() + 1
    while gate.inflight and monotonic() < deadline:
        gate.observe(25, 32, 420)
        sleep(.005)
    assert not gate.inflight
    assert not gate.ready(25)


def test_learned_gate_observes_calibrated_causal_checks():
    from time import monotonic, sleep
    from training_suite.sophon_duplex_policy import DuplexTurnGate

    class Scorer:
        threshold = .9
        checkpoints = (200, 350, 500, 800)

        def __init__(self):
            self.calls = 0

        def __call__(self, pcm):
            self.calls += 1
            return {"finished": .1, "backchannel": 0.}

        def threshold_at(self, silence_ms):
            assert silence_ms in self.checkpoints
            return self.threshold

    scorer = Scorer()
    gate = DuplexTurnGate(scorer)
    for seq in range(100):
        gate.append(seq, bytes(640))
    gate.begin(0)
    for seq, silence in enumerate((0, 32, 160, 192, 224, 288, 352, 448, 512, 640, 800, 1200, 1600)):
        gate.observe(100 + seq, silence, 400)
        deadline = monotonic() + 1
        while gate.inflight and monotonic() < deadline:
            gate.observe(100 + seq, silence, 400)
            sleep(.002)
        assert not gate.inflight
    assert scorer.calls == 4
    assert gate.latest.check_ms == 800
    assert not gate.ready(100)
