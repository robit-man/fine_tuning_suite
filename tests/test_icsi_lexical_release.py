import importlib
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_timed_word_features_exclude_partial_words_and_future_context(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    fit = importlib.import_module("fit_icsi_lexical_release")
    words = [(0.6, 0.2, ["before"]), (0.9, 0.7, ["early"]), (1.1, 1.0, ["finish"]),
             (1.3, 1.15, ["partial"]), (1.8, 1.4, ["future"])]
    by_end = [entry[0] for entry in words]
    prefix = fit.draft_words((by_end, words), 0.5, 1.2)
    assert prefix == ["early", "finish"]
    changed = [*words[:3], (1.3, 1.15, ["changed"]), (1.8, 1.4, ["suffix"])]
    assert fit.draft_words((by_end, changed), 0.5, 1.2) == prefix
    assert fit.word_features(prefix, False) == {"word_count": 2}
    assert fit.word_features(prefix, True)["suffix:early finish"] == 1


def test_missing_drafts_remain_in_the_calibration_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    fit = importlib.import_module("fit_icsi_lexical_release")
    scores = np.asarray([-np.inf] * 38 + [0.1, 0.8])
    cutoff = fit.cutoff_at_budget(scores, .025)
    assert cutoff > 0.1
    assert (scores >= cutoff).sum() == 1


def test_recognizer_receives_only_audio_in_the_speculative_draft(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    runner = importlib.import_module("replay_icsi_lexical_release")
    caller = b"\x01\x00" * runner.LEAD
    row = {"boundary_s": 10, "word_cutoff_s": 10, "draft_delay_s": .2, "draft_boundary_error_s": 0,
           "meeting": "test", "channel": "a", "act_id": "test.a.dialogueact00"}
    sources = {("test", "a"): object()}
    for future in (b"\x02\x00", b"\x03\x00"):
        original = caller + future * runner.TAIL
        row["headset_slice_sha256"] = sha256(original).hexdigest()
        monkeypatch.setattr(runner, "read_clip", lambda *_: original)
        pcm, budget_ms = runner.draft_audio(row, sources)
        assert pcm == caller
        assert budget_ms == 312


def test_compact_encoder_keeps_only_draft_frames_and_alignment_padding(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    runner = importlib.import_module("replay_icsi_lexical_release")
    monkeypatch.setattr(runner.WhisperModel, "encode", lambda _, features: features)
    encoder = runner.PrefixWhisper.__new__(runner.PrefixWhisper)
    encoder.feature_extractor = SimpleNamespace(hop_length=160)
    encoder.draft_samples = 32_000
    full = np.arange(80 * 3000).reshape(80, 3000)
    compact = encoder.encode(full)
    assert compact.shape == (80, 202)
    np.testing.assert_array_equal(compact, full[:, :202])


def test_capped_decoder_records_the_engine_limit_instead_of_the_request(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    runner = importlib.import_module("replay_icsi_lexical_release")
    decoder = runner.MeasuredWhisper.__new__(runner.MeasuredWhisper)
    decoder.decoded_tokens = []
    decoder.decode_caps = []
    generation = SimpleNamespace(sequences_ids=[[7] * 18])
    monkeypatch.setattr(runner.WhisperModel, "generate_with_fallback", lambda *_: (generation,))
    decoder.generate_with_fallback(None, [1, 2, 3, 4], None, SimpleNamespace(max_new_tokens=32))
    assert decoder.decoded_tokens == decoder.decode_caps == [18]
