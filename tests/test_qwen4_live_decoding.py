"""Live Prism decoding: optional sampling, a thinking budget, and the runtime transcript."""

import json
import wave
from threading import Event
from types import SimpleNamespace

import pytest

from training_suite import live_transcript
from training_suite.models.qwen4_audio_backplane import (
    Qwen4AudioBackplane,
    Qwen4AudioInput,
    Qwen4HostExpertWeights,
    choose_token,
    sampling_generator,
    validate_sampling,
)

torch = pytest.importorskip("torch")

IDS = {"<|audio_pad|>": 17, "<think>": 24, "</think>": 25, "<tool_call>": 26, "</tool_call>": 27}


def test_host_expert_cache_preserves_values_and_evicts_the_least_recent_matrix():
    weights = torch.arange(48, dtype=torch.bfloat16).reshape(3, 4, 4)
    experts = SimpleNamespace(gate_up_proj=weights, down_proj=weights + 10, num_experts=3, act_fn=torch.nn.functional.silu)
    size = weights[0].nbytes
    cache = Qwen4HostExpertWeights(experts, "cpu", 2 * size)

    assert torch.equal(cache.gate_up_proj[0], experts.gate_up_proj[0])
    assert torch.equal(cache.down_proj[0], experts.down_proj[0])
    assert torch.equal(cache.gate_up_proj[0], experts.gate_up_proj[0])
    assert torch.equal(cache.gate_up_proj[1], experts.gate_up_proj[1])
    assert list(cache.weights) == [("gate_up_proj", 0), ("gate_up_proj", 1)]
    assert (cache.bytes, cache.hits, cache.misses, cache.peak_bytes) == (size * 2, 1, 3, size * 2)

    cache.reset()
    assert not cache.weights and cache.bytes == cache.hits == cache.misses == cache.peak_bytes == 0
    too_small = Qwen4HostExpertWeights(experts, "cpu", size - 1)
    assert torch.equal(too_small.down_proj[0], experts.down_proj[0])
    assert not too_small.weights


def _scores(values, width=32):
    scores = torch.full((1, width), -torch.inf)
    for token_id, score in values.items():
        scores[0, token_id] = score
    return scores


def test_sampling_settings_are_validated():
    assert validate_sampling(None) is None
    settings = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}
    assert validate_sampling(settings) == settings
    for bad in ({"temperature": -1}, {"top_p": 0}, {"top_k": 1.5}, {"repetition_penalty": 0.5},
                {"seed": "x"}, {"min_p": 0.1}, []):
        with pytest.raises(ValueError):
            validate_sampling(bad)


def test_greedy_is_kept_without_sampling_and_at_zero_temperature():
    scores = _scores({5: 3.0, 6: 2.0})
    assert choose_token(scores, [], None, None).item() == 5
    assert choose_token(scores, [], {"temperature": 0}, sampling_generator({"temperature": 0}, "cpu")).item() == 5


def test_repetition_penalty_moves_off_an_already_generated_token():
    scores = _scores({5: 3.0, 6: 2.9})
    settings = {"temperature": 0, "repetition_penalty": 1.2}
    assert choose_token(scores, [5], settings, None).item() == 6
    assert choose_token(scores, [], settings, None).item() == 5


def test_top_k_and_top_p_restrict_sampling_and_seed_reproduces():
    scores = _scores({5: 4.0, 6: 3.9, 7: -5.0})
    only_best = {"temperature": 1.0, "top_k": 1}
    assert {choose_token(scores, [], only_best, sampling_generator(only_best, "cpu")).item()
            for _ in range(20)} == {5}
    nucleus = {"temperature": 1.0, "top_p": 0.5}
    assert {choose_token(scores, [], nucleus, sampling_generator(nucleus, "cpu")).item()
            for _ in range(20)} == {5}
    seeded = {"temperature": 1.0, "seed": 7}
    first = [choose_token(scores, [], seeded, generator).item()
             for generator in [sampling_generator(seeded, "cpu")] for _ in range(12)]
    again = [choose_token(scores, [], seeded, generator).item()
             for generator in [sampling_generator(seeded, "cpu")] for _ in range(12)]
    assert first == again and set(first) <= {5, 6}


class _LoopingThinker:
    """A model that would keep thinking forever and answers once the block closes."""

    config = SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                             max_position_embeddings=128)
    generation_config = SimpleNamespace(eos_token_id=[3])

    def __init__(self):
        self.table = torch.nn.Embedding(32, 2)

    def get_input_embeddings(self):
        return self.table

    def __call__(self, **options):
        token = options["input_ids"][0, -1].item()
        values = {25: {9: 5.0}, 9: {3: 5.0}}.get(token, {20: 5.0, 3: 1.0})
        return SimpleNamespace(logits=_scores(values).unsqueeze(1), cache=None)


def _thinker(**options):
    tokenizer = SimpleNamespace(tokenize_segment=lambda key, **_: [IDS[key]])
    return Qwen4AudioBackplane(_LoopingThinker(), tokenizer, None, None, reasoning_effort="low",
                               defer_eos_in_native_blocks=True, **options)


def test_runaway_thinking_exhausts_the_budget_without_a_thinking_budget():
    tokens, finished = _thinker().generate_token_ids(Qwen4AudioInput(torch.tensor([[1]])), max_new_tokens=12,
                                                     cancelled=Event())
    assert not finished and 25 not in tokens


def test_thinking_budget_closes_reasoning_and_leaves_room_for_the_answer():
    tokens, finished = _thinker(thinking_budget=4).generate_token_ids(
        Qwen4AudioInput(torch.tensor([[1]])), max_new_tokens=12, cancelled=Event())
    assert finished
    assert tokens == [24, 20, 20, 20, 20, 25, 9]


def test_thinking_budget_requires_a_discrete_close_token():
    tokenizer = SimpleNamespace(tokenize_segment=lambda key, **_: [17] if key == "<|audio_pad|>" else [24])
    with pytest.raises(ValueError, match="</think>"):
        Qwen4AudioBackplane(_LoopingThinker(), tokenizer, None, None, reasoning_effort="low", thinking_budget=4)
    with pytest.raises(ValueError, match="positive"):
        _thinker(thinking_budget=0)


def test_live_transcript_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOSPHOR_TRANSCRIPT_DIR", raising=False)
    live_transcript.record("reply", text="hello")
    assert live_transcript.save_input("s", 1, b"\0\0", 16000) is None
    assert not list(tmp_path.iterdir())


def test_live_transcript_records_text_audio_and_retained_context(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TRANSCRIPT_DIR", str(tmp_path / "transcript"))
    path = live_transcript.save_input("abc", 3, b"\x01\x00" * 1600, 16000)
    with wave.open(path) as audio:
        assert (audio.getframerate(), audio.getnframes()) == (16000, 1600)
    history = [{"role": "system", "content": "be brief"},
               {"role": "user", "content": "", "_projected_audio": [0] * 12},
               {"role": "assistant", "content": "I remember you.",
                "tool_calls": [{"function": {"name": "memory_search"}}]},
               {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "audio"}]}]
    live_transcript.record("model_output", raw="<think>x</think>Hi", history_tail=live_transcript.history_tail(history))
    rows = [json.loads(line) for line in (tmp_path / "transcript/transcript.jsonl").read_text().splitlines()]
    assert rows[0]["raw"] == "<think>x</think>Hi"
    assert [row["content"] for row in rows[0]["history_tail"]] == [
        "be brief", "[retained audio, 12 rows]", "I remember you.", "hi [audio]"]
    assert rows[0]["history_tail"][2]["tool_calls"] == ["memory_search"]
