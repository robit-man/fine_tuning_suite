"""Render a research contrast by restricting the native emphasis delta to marked token rows."""

from pathlib import Path
import json
import os
import runpy
import sys
from threading import RLock

import torch

def scoped_memory(stock, changed, marked, prefix):
    if (stock.shape != changed.shape or stock.ndim != 3 or marked.ndim != 2
            or marked.shape != (stock.shape[0], stock.shape[1] - prefix)
            or marked.dtype != torch.bool or prefix < 0):
        raise ValueError("native text memory has an unexpected token clock")
    active = torch.zeros(stock.shape[:2], device=stock.device, dtype=torch.bool)
    active[:, prefix:] = marked
    return torch.where(active.unsqueeze(-1), changed, stock), active

def self_check():
    old = torch.arange(18, dtype=torch.float32).reshape(1, 6, 3)
    new = old + 30
    result, mask = scoped_memory(old, new, torch.tensor([[False, True, False, False]]), 2)
    assert mask.tolist() == [[False, False, False, True, False, False]]
    assert torch.equal(result[~mask], old[~mask])
    assert torch.equal(result[mask], new[mask])

def launch():
    self_check()
    if sys.argv[1:] == ["--self-check"]:
        return
    root = Path(os.environ["SCOPED_TALKER_UPSTREAM"])
    sys.path.insert(0, str(root / "sophon_expressive"))
    import talker220_model as module

    entry = Path(os.environ["SCOPED_CAPTURE_ENTRY"])
    nominal = os.environ["S_SPGAIN"]
    requested = os.environ["SCOPED_EMPHASIS_GAIN"]
    if nominal != "3" or requested not in {"2", "4"} or float(os.environ.get("S_EVGAIN", "1")) != 1:
        raise ValueError("use the pinned native emphasis settings and original event gain")
    log_path = Path(os.environ["SCOPED_EMPHASIS_MEMORY_LOG"])
    original = module.S220.memory
    lock = RLock()

    def memory(model, ids, padding, language):
        with lock:
            stock = original(model, ids, padding, language)
            event = (model.cond or {}).get("evv")
            if event is None:
                return stock
            marked = (event[..., module.EV_NC:module.EV_NC+2] != 0).any(dim=-1) & ~padding
            if not marked.any():
                return stock
            offset = model._off
            try:
                os.environ["S_SPGAIN"] = requested
                changed = original(model, ids, padding, language)
            finally:
                os.environ["S_SPGAIN"] = nominal
            if model._off != offset:
                raise ValueError("emphasis changed the native prefix geometry")
            output, active = scoped_memory(stock, changed, marked, offset)
            native_changed = (stock != changed).any(dim=-1)
            output_changed = (stock != output).any(dim=-1)
            if (output_changed & ~active).any():
                raise ValueError("an unmarked token changed in the isolated control")
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "tokens": ids.shape[1],
                    "marked": int(active.sum()),
                    "globally_changed_unmarked": int((native_changed & ~active).sum()),
                    "scoped_changed_marked": int(output_changed.sum()),
                }) + "\n")
            return output

    module.S220.memory = memory
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        module.S220.memory = original

if __name__ == "__main__":
    launch()
