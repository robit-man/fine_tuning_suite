import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.models.qwen4_tool_adapter import SCHEMA, install_adapter, load_attention_adapter


def test_qwen4_low_rank_checkpoint_preserves_base_and_loads_exact_update(tmp_path):
    def frozen_model():
        model = torch.nn.Module()
        model.config = SimpleNamespace(layer_types=["indexed_attention"])
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.o_proj = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            layer.self_attn.o_proj.weight.copy_(torch.eye(2))
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([layer])
        return model.requires_grad_(False)

    name = "model.layers.0.self_attn.o_proj"
    model = frozen_model()
    adapter = install_adapter(model, depth=1, rank=1, alpha=1)[name]
    value = torch.tensor([[1.0, 2.0]])
    torch.testing.assert_close(adapter(value), value)
    with torch.no_grad():
        adapter.down.fill_(1)
        adapter.up.fill_(2)
    base_index, base_config = tmp_path / "model.safetensors.index.json", tmp_path / "config.json"
    base_index.write_bytes(b"index")
    base_config.write_bytes(b"config")
    artifact = tmp_path / "attention.safetensors"
    metadata = {"schema": SCHEMA, "depth": "1", "rank": "1", "alpha": "1.0",
                "base_index_sha256": hashlib.sha256(b"index").hexdigest(),
                "base_config_sha256": hashlib.sha256(b"config").hexdigest()}
    save_file({f"{name}.down": adapter.down, f"{name}.up": adapter.up}, artifact, metadata)
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    restored = frozen_model()
    assert load_attention_adapter(restored, tmp_path, artifact, digest) == [name]
    torch.testing.assert_close(restored.get_submodule(name)(value), torch.tensor([[7.0, 8.0]]))
    assert all(not parameter.requires_grad for parameter in restored.parameters())

    parent_layer = restored.get_submodule(name)
    with pytest.raises(ValueError, match="exactly the loaded targets"):
        load_attention_adapter(restored, tmp_path, artifact, digest, replace_targets=[])
    tensors = {f"{name}.down": adapter.down, f"{name}.up": -torch.ones_like(adapter.up)}
    save_file(tensors, artifact, {**metadata, "alpha": "2"})
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="enabled rank and scale"):
        load_attention_adapter(restored, tmp_path, artifact, digest, replace_targets=[name])
    torch.testing.assert_close(parent_layer(value), torch.tensor([[7.0, 8.0]]))

    save_file(tensors, artifact, {**metadata, "alpha": "1"})
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert load_attention_adapter(restored, tmp_path, artifact, digest, replace_targets=[name]) == [name]
    assert restored.get_submodule(name) is parent_layer
    torch.testing.assert_close(parent_layer(value), torch.tensor([[-2.0, -1.0]]))
    fresh = frozen_model()
    load_attention_adapter(fresh, tmp_path, artifact, digest)
    torch.testing.assert_close(parent_layer(value), fresh.get_submodule(name)(value))

    base_config.write_bytes(b"different config")
    with pytest.raises(ValueError, match="SHA-256"):
        load_attention_adapter(frozen_model(), tmp_path, artifact, digest)


def test_receipt_scorer_requires_serial_dependency_even_with_correct_final_value(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    from fit_prism_receipt_adapter import independent_eval
    from prism_receipt_tasks import make_cases

    case = next(make_cases("holdout"))
    first, second = (NativeToolCall(f"call_{i}", name, args)
                     for i, [(name, args, _, _)] in enumerate(case["rounds"]))
    final = NativeAssistantTurn(case["answer"], ())

    class RecordedBackplane:
        def __init__(self, turns):
            self.turns = iter(turns)

        def complete_turn(self, messages, **options):
            return next(self.turns)

    serial = RecordedBackplane([NativeAssistantTurn("", (first,)), NativeAssistantTurn("", (second,)), final])
    premature = RecordedBackplane([NativeAssistantTurn("", (first, second)), final])
    assert independent_eval(serial, [case], tmp_path / "serial.jsonl", 96)["passed"] == 1
    assert independent_eval(premature, [case], tmp_path / "premature.jsonl", 96)["passed"] == 0
