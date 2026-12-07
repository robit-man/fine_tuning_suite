import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/host_talker_embeddings.py"
SPEC = importlib.util.spec_from_file_location("host_talker_embeddings", SOURCE)
HOST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HOST)


class NativeTalker(torch.nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.register_buffer("emb", embeddings.bfloat16(), persistent=False)
        self.cond = None

    def memory(self, ids, ipad, lang):
        text = self.emb[ids]
        if self.cond:
            if self.cond.get("broken"):
                raise RuntimeError("encoder fixture failed")
            return torch.cat((self.emb[self.cond["ctxt"]], text), dim=1)
        return text


def test_packed_rows_preserve_native_text_and_optional_context():
    spec = SimpleNamespace(S220=NativeTalker)
    HOST.use_host_embeddings(spec)
    table = torch.arange(100, dtype=torch.float32).reshape(25, 4)
    original, host = NativeTalker(table), spec.S220(table)
    ids = torch.tensor([[12, 1, 12], [11, 12, 2]])
    context = torch.tensor([[22, 2], [0, 12]])
    for condition in (None, {"ctx": True, "ctxt": context}):
        original.cond = host.cond = condition
        assert torch.equal(original.memory(ids, None, None), host.memory(ids, None, None))
        assert not host.emb.numel()
        if condition:
            assert condition["ctxt"] is context


def test_encoder_error_releases_transferred_rows_and_restores_context():
    spec = SimpleNamespace(S220=NativeTalker)
    HOST.use_host_embeddings(spec)
    host = spec.S220(torch.zeros(8, 3))
    context = torch.tensor([[5]])
    host.cond = {"ctx": True, "ctxt": context, "broken": True}
    with pytest.raises(RuntimeError, match="encoder fixture failed"):
        host.memory(torch.tensor([[1, 2]]), None, None)
    assert not host.emb.numel()
    assert host.cond["ctxt"] is context
