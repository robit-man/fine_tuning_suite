"""Matched research worker that exposes changed K/V rows at their text cursor."""
from ast import NodeTransformer, fix_missing_locations, parse, unparse
from functools import partial, wraps
from hashlib import file_digest
from inspect import getsource, unwrap
from pathlib import Path
from textwrap import dedent
from threading import local
import importlib
import os
import runpy
import sys

import torch

EXPERIMENTS = Path(__file__).resolve().parent
ROOT = EXPERIMENTS.parents[1]
ENGINE_SHA = "e9a6306f5ecc7f7ecf816608cc5624cbf9c0f325a43c6efbce9b8ecb22069363"


def gated_key_value(engine, block, token_positions, *, direct_keys=True, direct_values=True):
    use_changed = engine.changed_rows & (token_positions <= engine.cur[:, None])
    selection = use_changed[:, None, :, None]
    keys = engine.ck[block]
    values = engine.cv[block]
    if direct_keys:
        keys = torch.where(selection, engine.changed_k[block], keys)
    if direct_values:
        values = torch.where(selection, engine.changed_v[block], values)
    return keys, values


def ramped_key_value(engine, block, token_positions):
    reached = engine.changed_rows & (token_positions <= engine.cur[:, None])
    # Use the previous step's advancing cursor. At the row boundary the
    # original K/V is exact, and one token later the directed K/V is exact.
    fraction = (engine.cf[:, None] - token_positions).clamp(0, 1)
    fraction = torch.where(reached, fraction, 0.0)[:, None, :, None]
    memory = []
    for original, directed in ((engine.ck[block], engine.changed_k[block]),
                               (engine.cv[block], engine.changed_v[block])):
        blend = fraction.to(original.dtype)
        mixed = torch.lerp(original, directed, blend)
        memory.append(torch.where(blend == 0, original, torch.where(blend == 1, directed, mixed)))
    return tuple(memory)


def gated_step(original, key_value=gated_key_value):
    class GatedAttention(NodeTransformer):
        changed = 0

        def visit_Call(self, expression):
            self.generic_visit(expression)
            if (unparse(expression.func) == "F.scaled_dot_product_attention"
                    and [unparse(arg) for arg in expression.args] == ["q", "s.ck[i]", "s.cv[i]"]):
                self.changed += 1
                return parse("F.scaled_dot_product_attention(q, *gated_key_value(s, i, tix), attn_mask=cbias)",
                             mode="eval").body
            return expression

    method = unwrap(original)
    syntax = parse(dedent(getsource(method)))
    tree = GatedAttention()
    tree.visit(syntax)
    if tree.changed != 1:
        raise ValueError("Expected one native cross-attention call in the pinned decoder step")
    env = {**method.__globals__, "gated_key_value": key_value}
    exec(compile(fix_missing_locations(syntax), method.__code__.co_filename, "exec"), env)
    return env["_step"]


def attach(module, scope, key_value=gated_key_value):
    engine = module.Engine
    state = local()
    native_scope = scope.scoped_memory
    native_init, native_load = engine.__init__, engine.load
    fence = runpy.run_path(str(ROOT / "training_suite/sophon_causal_drain.py"))["fence_terminal_drains"]
    fenced = False

    def mark_memory(stock, changed, marks, prefix):
        result, active = native_scope(stock, changed, marks, prefix)
        if stock.shape[0] != 1:
            raise ValueError("The candidate worker prepares one text request per call")
        state.mark = (stock[0], active[0])
        return result, active

    @wraps(native_init)
    def init(self, *args, **kwargs):
        nonlocal fenced
        native_init(self, *args, **kwargs)
        if not fenced:
            fence(sys.modules["engine220"])
            fenced = True
        self.changed_k = torch.zeros_like(self.ck)
        self.changed_v = torch.zeros_like(self.cv)
        self.changed_rows = torch.zeros_like(self.mpad)

    @wraps(native_load)
    def load(self, slot, memory, length, context, g=None):
        captured = getattr(state, "mark", None)
        state.mark = None
        self.changed_rows[slot].zero_()
        if captured is None:
            return native_load(self, slot, memory, length, context, g)
        stock, mask = captured
        extent = len(memory)
        if len(stock) < extent or mask.shape != stock.shape[:1]:
            raise ValueError("Scoped memory no longer matches the pinned compiled request")
        native_load(self, slot, memory, length, context, g)
        self.changed_k[:, slot, :, :extent].copy_(self.ck[:, slot, :, :extent])
        self.changed_v[:, slot, :, :extent].copy_(self.cv[:, slot, :, :extent])
        native_load(self, slot, stock[:extent], length, context, g)
        self.changed_rows[slot, :extent].copy_(mask[:extent])

    # Capture the gated operation in the same native CUDA graph as the decoder.
    step = gated_step(engine._step, key_value)
    engine.__init__, engine.load, engine._step = init, load, step
    scope.scoped_memory = mark_memory


def self_check(module):
    from types import SimpleNamespace

    stock = torch.arange(12).view(1, 2, 1, 3, 2)
    changed = stock + 17
    engine = SimpleNamespace(cur=torch.tensor([0, 1]),
                             changed_rows=torch.tensor([[False, True, True], [True, False, True]]),
                             ck=stock, cv=stock + 100, changed_k=changed, changed_v=changed + 100)
    positions = torch.arange(3).expand(2, -1)
    keys, values = gated_key_value(engine, 0, positions)
    assert torch.equal(keys[0], stock[0, 0])
    assert torch.equal(keys[1, 0, 0], changed[0, 1, 0, 0])
    assert torch.equal(keys[1, 0, 1:], stock[0, 1, 0, 1:])
    assert torch.equal(values, keys + 100)
    changed_keys, stock_values = gated_key_value(engine, 0, positions, direct_values=False)
    assert torch.equal(changed_keys, keys)
    assert torch.equal(stock_values, engine.cv[0])
    stock_keys, changed_values = gated_key_value(engine, 0, positions, direct_keys=False)
    assert torch.equal(stock_keys, engine.ck[0])
    assert torch.equal(changed_values, values)
    engine.cur += 1
    assert torch.equal(gated_key_value(engine, 0, positions)[0][0, 0, 1], changed[0, 0, 0, 1])
    candidate = gated_step(module.Engine._step)
    assert candidate.__wrapped__.__code__.co_name == "_step"

    engine.ck, engine.cv = stock.float(), (stock + 100).float()
    engine.changed_k, engine.changed_v = changed.float(), (changed + 100).float()
    engine.cur = torch.tensor([1, 1])
    engine.cf = torch.tensor([1.0, 1.25])
    keys, values = ramped_key_value(engine, 0, positions)
    assert torch.equal(keys[0], engine.ck[0, 0])
    assert torch.equal(keys[1, 0, 0], engine.changed_k[0, 1, 0, 0])
    assert torch.equal(keys[1, 0, 1:], engine.ck[0, 1, 0, 1:])
    assert torch.equal(values, keys + 100)
    engine.cf[0] += 0.5
    keys, values = ramped_key_value(engine, 0, positions)
    assert torch.equal(keys[0, 0, 1], engine.ck[0, 0, 0, 1] + 8.5)
    assert torch.equal(keys[0, 0, 2], engine.ck[0, 0, 0, 2])
    assert torch.equal(values, keys + 100)
    engine.cur[0] += 1
    engine.cf[0] += 0.5
    keys, _ = ramped_key_value(engine, 0, positions)
    assert torch.equal(keys[0, 0, 1], engine.changed_k[0, 0, 0, 1])
    assert torch.equal(keys[0, 0, 2], engine.ck[0, 0, 0, 2])
    assert gated_step(module.Engine._step, ramped_key_value).__wrapped__.__code__.co_name == "_step"
    print("Two-slot hard gate, key and value isolation, fractional ramp and pinned native step preflight passed.")


def main():
    checkout = os.environ.get("SCOPED_TALKER_UPSTREAM", ROOT / "runs/sophon-omni-native/intake/sophon")
    upstream = Path(checkout).resolve() / "sophon_expressive"
    with (upstream / "talker220_engine.py").open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != ENGINE_SHA:
            raise ValueError("The native decoder step does not match the pinned source")
    sys.path[:0] = [str(upstream), str(EXPERIMENTS)]
    module = importlib.import_module("talker220_engine")
    if sys.argv[1:] == ["--self-check"]:
        self_check(module)
        return
    mode = os.environ["EMPHASIS_ATTENTION_MODE"]
    treatments = {
        "stock": gated_key_value,
        "cursor": gated_key_value,
        "ramp": ramped_key_value,
        "keys": partial(gated_key_value, direct_values=False),
        "values": partial(gated_key_value, direct_keys=False),
    }
    if mode not in treatments:
        raise ValueError(f"Unknown emphasis attention treatment: {mode}")
    scope = importlib.import_module("replay_local_native_emphasis")
    attach(module, scope, treatments[mode])
    if mode != "stock":
        scope.launch()
    else:
        runpy.run_path(os.environ["SCOPED_CAPTURE_ENTRY"], run_name="__main__")


if __name__ == "__main__":
    main()
