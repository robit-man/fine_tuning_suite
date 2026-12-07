"""Keep the original Talker text embedding table on the host for native inference."""

import torch


def use_host_embeddings(spec):
    original = spec.S220

    class HostEmbeddingTalker(original):
        def __init__(self, embeddings):
            table = embeddings.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            super().__init__(table.new_empty((0, table.shape[-1])))
            self.host_embedding_table = table

        @torch.no_grad()
        def memory(self, ids, ipad, lang):
            condition = self.cond or {}
            context_ids = condition.get("ctxt") if condition.get("ctx") is not None else None
            lookup = ids.reshape(-1)
            if context_ids is not None:
                lookup = torch.cat((lookup, context_ids.reshape(-1)))
            packed = self.host_embedding_table.index_select(0, lookup.to("cpu")).to(ids.device)
            remapped = torch.arange(len(lookup), device=ids.device, dtype=ids.dtype)
            empty = self.emb
            self.emb = packed
            if context_ids is not None:
                condition["ctxt"] = remapped[ids.numel():].reshape_as(context_ids)
            try:
                return super().memory(remapped[:ids.numel()].reshape_as(ids), ipad, lang)
            finally:
                self.emb = empty
                if context_ids is not None:
                    condition["ctxt"] = context_ids

    spec.S220 = HostEmbeddingTalker


def keep_graph_weights_in_native_precision(spec, *, decoder=False):
    """Materialize weights using the precision of the original CUDA graph."""
    original_load = spec.load

    def load(*args, **kwargs):
        model, tokenizer = original_load(*args, **kwargs)
        flow = model.fm
        flow.U = flow.U.bfloat16()
        if decoder:
            for layer in model.dec.layers:
                # Cross-attention input projections also build the text cache in
                # FP32 and must retain their original tensors.
                attn = layer.self_attn
                attn.in_proj_weight.data = attn.in_proj_weight.detach().bfloat16()
                attn.in_proj_bias.data = attn.in_proj_bias.detach().bfloat16()
                for affine in (attn.out_proj, layer.multihead_attn.out_proj, layer.linear1, layer.linear2):
                    affine.bfloat16()
            for affine in (model.vin[0], model.out, model.stop, model.adv, *flow.modules()):
                if isinstance(affine, torch.nn.Linear):
                    affine.bfloat16()

        def graph_only(operation):
            def convert(value):
                if (not torch.is_autocast_enabled("cuda")
                        or torch.get_autocast_dtype("cuda") != torch.bfloat16):
                    raise RuntimeError("the compact Talker weights require the native BF16 CUDA graph")
                return operation(value)
            return convert

        flow.to_z = graph_only(flow.to_z)
        flow.from_z = graph_only(flow.from_z)
        return model, tokenizer

    spec.load = load
