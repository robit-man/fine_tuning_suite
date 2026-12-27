from __future__ import annotations

import json
from types import SimpleNamespace
import wave

import pytest

from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA
from training_suite.training.audio_bridge_training import (
    MEDIA_SUFFIX_PROMPT,
    MEDIA_SYSTEM_PROMPT,
    AudioBridgeCollator,
    AudioBridgeTrainingConfig,
    _dataset_provenance,
    _native_floor_losses,
    _sampling_group,
    _select_validation_records,
    _signal_ready,
    load_audio_bridge_records,
)


def test_native_floor_distillation_uses_original_choice_order_and_first_answer():
    torch = pytest.importorskip("torch")
    tokenizer = SimpleNamespace(encode=lambda letter, **_: ["ABCD".index(letter) + 2])
    record = {
        "native_floor_instruction": ("Options:\nA. just a backchannel, not taking the turn\n"
                                     "B. not finished, still talking\nC. finished, the assistant can reply\n"
                                     "D. hesitating or asking to wait"),
        "assistant_target": "C",
        "floor_label": "speaker_handoff",
        "teacher_probabilities": {"finished": .6, "continuing": .2, "backchannel": .05, "waiting": .15},
    }
    logits = torch.randn(1, 3, 12, requires_grad=True)
    result = SimpleNamespace(logits=logits, selected_positions=torch.tensor([9, 10, 11]))
    labels = torch.tensor([[-100, -100, 4, 10, 11]])
    loss, release = _native_floor_losses(result, record, tokenizer, labels)
    expected = torch.nn.functional.kl_div(logits[0, 0, 2:6].log_softmax(dim=-1),
                                          torch.tensor([.05, .2, .6, .15]), reduction="sum")
    assert torch.allclose(loss, expected)
    assert release is not None
    released_record = {**record, "floor_label": "teacher_only"}
    assert _native_floor_losses(result, released_record, tokenizer, labels)[1] is None
    confident = logits.detach().clone()
    confident[0, 0, 4] += 12
    confident_result = SimpleNamespace(logits=confident, selected_positions=result.selected_positions)
    assert _native_floor_losses(confident_result, record, tokenizer, labels)[1] < release
    loss.backward()
    assert logits.grad[0, 0, 2:6].abs().sum() > 0
    assert not logits.grad[0, 1:].any()
    with pytest.raises(ValueError, match="registered choice token"):
        _native_floor_losses(result, record, tokenizer, torch.tensor([[-100, 2, 10]]))


def test_unreviewed_floor_teacher_has_a_separate_training_group_and_no_heldout_rows(tmp_path):
    record = {"schema": AUDIO_BRIDGE_DATASET_SCHEMA, "id": "teacher-only", "audio": "input.wav",
              "current_visual_input": False, "objective": "native_floor_decision", "floor_label": "teacher_only",
              "split": "validation", "assistant_target": "B"}
    assert _sampling_group(record) == "native_floor_teacher_only"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="outside training"):
        load_audio_bridge_records(manifest)


def test_training_prompt_matches_no_thinking_generation_prefill() -> None:
    assert MEDIA_SUFFIX_PROMPT.endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert "plain text inside both elements" in MEDIA_SYSTEM_PROMPT
    assert "never emit nested markup" in MEDIA_SUFFIX_PROMPT
    assert "never call a click a camera shutter" in MEDIA_SYSTEM_PROMPT
    assert "never call a click a camera shutter" in MEDIA_SUFFIX_PROMPT


def test_live_acoustic_training_keeps_task_speech_and_call_in_assistant_target():
    from training_suite.sophon_speculative_response import NATIVE_ACOUSTIC_LIVE_PROMPT, NATIVE_ACOUSTIC_TURN_PROMPT

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text, **_):
            return list(text.encode())

        def apply_chat_template(self, messages, *, tools, add_generation_prompt, **options):
            assert options["enable_thinking"] is False
            prefix = messages[0]["content"] + json.dumps(tools) + messages[1]["content"] + "<assistant>"
            if add_generation_prompt:
                return prefix
            return prefix + messages[-1]["content"] + json.dumps(messages[-1]["tool_calls"])

    row = {"objective": "native_acoustic_turn", "assistant_target": "I'll check the reading.",
           "tools": [{"type": "function", "function": {"name": "read_sensor"}}],
           "native_tool_calls": [{"type": "function", "function": {"name": "read_sensor", "arguments": {}}}]}
    for live, system in ((False, NATIVE_ACOUSTIC_TURN_PROMPT), (True, NATIVE_ACOUSTIC_LIVE_PROMPT)):
        collator = AudioBridgeCollator(None, Tokenizer(), native_live_prompt=live)
        prefix, suffix, labels = collator._tokenize_native_turn(row)
        assert bytes(prefix).decode().startswith(system + json.dumps(row["tools"]))
        assert len(labels) == len(suffix)
        assert bytes(token for token in labels if token != -100).decode() == (
            row["assistant_target"] + json.dumps(row["native_tool_calls"])
        )


def _wav(path) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x00" * 320)


def test_manifest_loader_rejects_visual_provenance(tmp_path) -> None:
    wav = tmp_path / "sample.wav"
    _wav(wav)
    record = {
        "schema": AUDIO_BRIDGE_DATASET_SCHEMA,
        "id": "bad",
        "audio": "sample.wav",
        "split": "train",
        "current_visual_input": True,
        "assistant_target": "<visual_observation>invented</visual_observation>",
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="visual provenance"):
        load_audio_bridge_records(manifest)


def test_training_config_rejects_missing_self_check_interval() -> None:
    with pytest.raises(ValueError, match="positive"):
        AudioBridgeTrainingConfig(
            target_source="target",
            omni_projector="projector",
            initial_checkpoint="checkpoint",
            dataset_manifest="manifest",
            output_dir="out",
            check_interval=0,
        )


def test_validation_sample_balances_sources_and_no_speech() -> None:
    records = [
        {"id": f"synthetic-{index}", "source": "synthetic", "transcript": "speech"}
        for index in range(20)
    ]
    records += [
        {"id": f"natural-{index}", "source": "natural", "transcript": "speech"}
        for index in range(8)
    ]
    records += [
        {"id": f"noise-{index}", "source": "procedural", "transcript": ""}
        for index in range(4)
    ]

    selected = _select_validation_records(records, limit=9, seed=7)

    assert len(selected) == 9
    assert {record["source"] for record in selected} == {
        "synthetic",
        "natural",
        "procedural",
    }
    assert sum(not record["transcript"] for record in selected) == 3
    assert [record["id"] for record in selected] == [
        record["id"]
        for record in _select_validation_records(records, limit=9, seed=7)
    ]


def test_collator_supervises_only_the_assistant_target(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    wav = tmp_path / "sample.wav"
    _wav(wav)

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return [ord(char) % 97 + 3 for char in text]

    class FeatureExtractor:
        def __call__(self, values, **_kwargs):
            return {
                "input_features": torch.zeros(len(values), 128, 4),
                "attention_mask": torch.ones(len(values), 4, dtype=torch.long),
            }

    collator = AudioBridgeCollator(FeatureExtractor(), Tokenizer())
    batch = collator(
        [
            {
                "audio_path": str(wav),
                "assistant_target": (
                    "<speech_transcript>hello</speech_transcript>"
                    "<audio_observation>quiet</audio_observation>"
                ),
            }
        ]
    )

    labels = batch["suffix_labels"][0]
    assert torch.all(labels[: len(collator.suffix_prompt_ids)] == -100)
    assert torch.all(labels[len(collator.suffix_prompt_ids) :] >= 0)


def test_ready_signal_is_atomic_machine_readable_evidence(tmp_path) -> None:
    path = tmp_path / "ready.json"

    _signal_ready(str(path), model="standard-ornith", device="cuda")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "robit.qwen3a-audio-bridge-training.v1"
    assert payload["status"] == "models-resident"
    assert payload["model"] == "standard-ornith"
    assert not path.with_name("ready.json.partial").exists()


def test_dataset_provenance_is_public_allowlisted(tmp_path) -> None:
    (tmp_path / "dataset_report.json").write_text(
        json.dumps(
            {
                "schema": "recovery.v1",
                "vocabulary_size": 8321,
                "maximum_numeral": 1000,
                "speaker_file": "/private/speaker.wav",
                "tts_endpoint": "http://127.0.0.1:18892/synthesize",
            }
        ),
        encoding="utf-8",
    )

    provenance = _dataset_provenance(tmp_path / "manifest.jsonl")

    assert provenance == {
        "schema": "recovery.v1",
        "vocabulary_size": 8321,
        "maximum_numeral": 1000,
    }
