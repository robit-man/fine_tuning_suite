"""Cache the exact frozen Qwen4 decoder prefix for repeated supervised examples."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import json

import torch


class FrozenPrefixCache:
    """Reuse prefix hidden states while executing the unchanged native decoder tail.

    The training model is in evaluation mode, the prefix and embedding are frozen,
    and supervised calls use no generation cache. Each packed sample remains owned
    by this process; its object identity and retained reference bind every cache entry.
    """

    def __init__(self, model, depth, max_mib):
        layers = model.model.layers
        if not 0 < depth < len(layers) or max_mib <= 0 or model.training:
            raise ValueError('Frozen-prefix reuse requires an eval model, a trainable tail and a positive cache budget')
        if getattr(model.config, 'output_router_logits', False):
            raise ValueError('Frozen-prefix reuse requires ordinary supervised logits without layer-output recording')
        self.model = model
        self.cut = len(layers) - depth
        self.budget = max_mib * 1024**2
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.verified = False
        self.active = None
        if model.get_input_embeddings().weight.requires_grad or any(
                p.requires_grad for layer in layers[:self.cut] for p in layer.parameters()):
            raise ValueError('Cannot reuse a prefix with trainable tensors')
        for index, layer in enumerate(layers[:self.cut]):
            layer.forward = self.wrap(layer.forward, index == self.cut - 1)

    def remember(self, sample, hidden):
        if hidden.requires_grad:
            raise ValueError('Frozen prefix produced a gradient-bearing state')
        size = hidden.numel() * hidden.element_size()
        if size > self.budget:
            return
        while self.bytes + size > self.budget:
            _, (_, previous) = self.entries.popitem(last=False)
            self.bytes -= previous.numel() * previous.element_size()
        with torch.inference_mode(False):
            stored = hidden.detach().to('cpu', copy=True)
        self.entries[id(sample)] = (sample, stored)
        self.bytes += size

    def wrap(self, original, boundary):
        @wraps(original)
        def forward(hidden_states, *args, **kwargs):
            if self.active is None:
                return original(hidden_states, *args, **kwargs)
            if kwargs.get('cache') is not None:
                raise ValueError('Do not reuse supervised prefix in native cached generation')
            sample, cached = self.active
            if cached is not None:
                if not boundary:
                    return hidden_states
                if tuple(hidden_states.shape) != tuple(cached.shape):
                    raise ValueError('Packed sample geometry changed during prefix reuse')
                return cached.to(hidden_states.device)
            result = original(hidden_states, *args, **kwargs)
            if boundary:
                self.remember(sample, result)
            return result
        return forward

    @contextmanager
    def route(self, sample):
        if self.active is not None:
            raise RuntimeError('Nested supervised prefix cache route')
        entry = self.entries.get(id(sample))
        if entry is not None:
            if entry[0] is not sample:
                raise RuntimeError('Packed sample cache identity changed')
            self.entries.move_to_end(id(sample))
            self.hits += 1
        else:
            self.misses += 1
        self.active = (sample, entry[1] if entry else None)
        try:
            yield
        finally:
            self.active = None

    def forward(self, sample, inputs, positions):
        with self.route(sample):
            logits = self.model(**inputs, use_cache=False, logits_to_keep=positions).logits
        if not self.verified and not torch.is_grad_enabled() and id(sample) in self.entries:
            # The first actual native validation sample must reproduce every logit byte.
            with self.route(sample):
                repeated = self.model(**inputs, use_cache=False, logits_to_keep=positions).logits
            if not torch.equal(logits, repeated):
                raise RuntimeError('Frozen-prefix reuse differs from the original native supervised forward')
            self.verified = True
            print(json.dumps({'phase': 'frozen_prefix_verified', 'prefix_layers': self.cut,
                              'exact_native_logits': True, 'shape': list(logits.shape), 'cache_bytes': self.bytes}), flush=True)
        return logits

    def stats(self):
        return {'hits': self.hits, 'misses': self.misses, 'entries': len(self.entries), 'bytes': self.bytes,
                'native_logits_equality_verified': self.verified}
