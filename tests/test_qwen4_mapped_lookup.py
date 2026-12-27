from types import SimpleNamespace
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file
from training_suite.models.qwen4_mapped_lookup import map_frozen_lookups


def test_mapping_preserves_duplicate_indices_and_each_shard_boundary(tmp_path):
    weight = torch.arange(96).view(24, 4).to(torch.bfloat16)
    original = torch.nn.Embedding.from_pretrained(weight)
    module = SimpleNamespace(ngram_embedding=original)
    layer = SimpleNamespace(ple=SimpleNamespace(ple_embedding=module))
    model = SimpleNamespace(config=SimpleNamespace(ple_layer_ids=[2], split_ngram_parts=3),
                            model=SimpleNamespace(layers=[None, layer]))
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    keys = [f"{prefix}.shard_{i}.weight" for i in range(3)]
    index = {key: f"{i % 2}.safetensors" for i, key in enumerate(keys)}
    for filename in set(index.values()):
        save_file({key: part for key, part in zip(keys, weight.chunk(3)) if index[key] == filename},
                  tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    assert map_frozen_lookups(model, tmp_path) == weight.nbytes
    ids = torch.tensor([[23, 7, 8, 23], [0, 16, 15, 16]])
    torch.testing.assert_close(module.ngram_embedding(ids), original(ids), rtol=0, atol=0)
    with pytest.raises(IndexError):
        module.ngram_embedding(torch.tensor([24]))
    with pytest.raises(IndexError):
        module.ngram_embedding(torch.tensor([-1]))
