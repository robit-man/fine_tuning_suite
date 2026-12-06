from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.sophon_harness_session import PhosphorConversation
from training_suite.sophon_runtime import NativeSpeechFailure, NativeToolResult


def test_prism_retains_completed_audio_and_receipts_without_a_second_decode():
    torch = pytest.importorskip("torch")
    packed = []
    call = NativeToolCall("fixture-id", "tool_search", {"family": "files"})

    def run_turn(messages, **_options):
        packed.append(messages)
        yield NativeAssistantTurn("", (call,))
        yield NativeToolResult(call, "ok", {"available_tools": ["workspace_file"]})
        yield NativeAssistantTurn("I found it.", ())

    media = SimpleNamespace(embeddings=torch.arange(16).reshape(1, 4, 4),
                            attention_mask=torch.tensor([[True, True, False, False]]))
    messages = [{"role": "system", "content": "Talk naturally."}, {"role": "user", "content": ""}]
    run = PhosphorConversation(run_turn, turns=1)
    list(run(messages, media=media, cancelled=Event()))
    list(run(messages, media=media, cancelled=Event()))
    assert [message["role"] for message in packed[-1]] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert torch.equal(packed[-1][1]["_projected_audio"], media.embeddings[0, :2])
    assert packed[-1][3]["tool_call_id"] == call.id
    assert "_projected_audio" not in packed[-1][-1]


def test_projected_audio_token_positions_follow_history_order():
    from training_suite.models.qwen4_audio_backplane import expand_audio_tokens

    tokens, positions = expand_audio_tokens([1, 100, 2, 3, 100, 4], 100, [[0, 0], [0, 0, 0]])
    assert tokens == [1, 100, 100, 2, 3, 100, 100, 100, 4]
    assert positions == [1, 2, 5, 6, 7]


def test_failed_speech_stays_out_of_later_native_turns():
    contexts = []

    def failed_turn(messages, **_options):
        contexts.append(messages)
        yield NativeAssistantTurn("Invalid speech markup.", ())
        yield NativeSpeechFailure("Speech worker rejected the markup.")

    conversation = PhosphorConversation(failed_turn)
    messages = [{"role": "system", "content": "Live policy."}, {"role": "user", "content": ""}]
    list(conversation(messages, media=None, cancelled=Event()))
    list(conversation(messages, media=None, cancelled=Event()))
    assert contexts == [messages, messages]


def test_live_workflow_guidance_uses_only_active_turn_receipts():
    pytest.importorskip("sophon_harness.tools")
    from training_suite.sophon_harness_session import phosphor_round_prompt

    inventory = [{"function": {"name": "peripheral_inventory"}}]
    call = NativeToolCall("observed", "peripheral_inventory", {"scope": "serial"})
    messages = [{"role": "system", "content": "Live policy."}, {"role": "user", "content": ""},
                NativeAssistantTurn("", (call,)).as_message(), NativeToolResult(call, "ok", {}).as_message()]
    prompt = phosphor_round_prompt(messages, inventory, 1)
    assert '"action": "serial"' in prompt[0]["content"]
    assert messages[0]["content"] == "Live policy."
    next_turn = [*messages, {"role": "user", "content": ""}]
    assert phosphor_round_prompt(next_turn, inventory, 4) is next_turn
