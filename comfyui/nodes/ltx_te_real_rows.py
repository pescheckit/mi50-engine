"""ltx_te_real_rows: LTX-2.5's text encoder (Gemma 4 12B, fp32 arithmetic) computes only the prompt's own tokens, same bits.

Prompts are padded on the left to 1024 tokens, the padding is masked out and the rows behind it are thrown away, but all
1024 rows went through every layer: 2.1 of the 2.7 s of GPU time were Linear GEMMs on padding. Here the layers get the
real rows only. Two things decide the bits and keep their old size:
- attention still sums over 1024 keys: q, k and v are put back behind zero rows for the one attention call (a masked key
  has weight exactly 0, so what stands there does not matter);
- rocBLAS picks another kernel, with another summation order, for k_proj, v_proj and down_proj below some row count, so
  these get zero rows in front up to MIN_ROWS; the k_proj of the global layers keeps all rows.
On the first encode of a process one sliding and one global layer also run the stock way on the same rows; on any
different bit the node switches itself off and says so. Only for one prompt without pictures; anything else runs as
before. LTX_TE_REAL_ROWS=0 disables.
"""
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}
MIN_ROWS = int(os.environ.get("LTX_TE_MIN_ROWS", "384"))
_state = {"ok": True, "checked": False}


def _front(x, n, dim):
    """x with zero rows in front of dimension dim, n rows in all"""
    if x.shape[dim] >= n:
        return x
    s = list(x.shape)
    s[dim] = n
    out = x.new_zeros(s)
    out.narrow(dim, n - x.shape[dim], x.shape[dim]).copy_(x)
    return out


def _install():
    import comfy.text_encoders.gemma4 as g4
    stock = g4.Gemma4Transformer.forward
    pick = g4.optimized_attention_for_device

    def rows_linear(m, n):
        def f(x):
            t = x.shape[1]
            return type(m).forward(m, _front(x, n, 1))[:, -t:]
        return f

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, position_ids=None, embeds_info=None,
                past_key_values=None, input_ids=None):
        def old():
            return stock(self, x, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens,
                         intermediate_output=intermediate_output, final_layer_norm_intermediate=final_layer_norm_intermediate,
                         dtype=dtype, position_ids=position_ids, embeds_info=embeds_info, past_key_values=past_key_values, input_ids=input_ids)
        cfg = self.config
        if not (_state["ok"] and embeds is not None and embeds.shape[0] == 1 and embeds.is_cuda and embeds.dtype == torch.float32
                and attention_mask is not None and attention_mask.shape == embeds.shape[:2] and position_ids is None
                and not embeds_info and past_key_values is None and intermediate_output == "all"
                and not cfg.hidden_size_per_layer_input and not cfg.num_kv_shared_layers):
            return old()
        n = embeds.shape[1]
        a = attention_mask[0].tolist()
        pad = a.index(1) if 1 in a else 0
        if pad == 0 or not all(v == 1 for v in a[pad:]) or n > min(v for v in cfg.sliding_attention if v):
            return old()

        # the stock mask for all n tokens (Gemma4Transformer.forward)
        lo = torch.finfo(embeds.dtype).min
        mask = 1.0 - attention_mask.to(embeds.dtype).reshape((1, 1, -1, n)).expand(1, 1, n, n)
        mask = mask.masked_fill(mask.to(torch.bool), lo)
        causal = torch.zeros(n, n, dtype=embeds.dtype, device=embeds.device)
        causal.masked_fill_(torch.ones_like(causal, dtype=torch.bool).triu_(1), lo)
        mask = mask + causal

        def pick_padded(device, mask=False, small_input=False):   # the callers below always pass mask=True: the encoder's own mask
            fn = pick(device, mask=True, small_input=small_input)

            def att(q, k, v, heads, mask=None, **kw):
                t = q.shape[2]
                q, k, v = (_front(z, n, 2) for z in (q, k, v))
                # sliding layers repeat their keys once n reaches the window (Gemma4Attention.forward)
                if k.shape[1] != heads and k.shape[1] == cfg.num_key_value_heads and n >= cfg.sliding_attention[0]:
                    r = heads // k.shape[1]
                    k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
                    kw.pop("enable_gqa", None)
                return fn(q, k, v, heads, mask=full_mask, **kw)[:, -t:]
            return att
        full_mask = mask

        swapped = []
        for layer in self.layers:
            at = layer.self_attn
            todo = [(at.k_proj, n if at.v_proj is None else MIN_ROWS), (layer.mlp.down_proj, MIN_ROWS)]
            if at.v_proj is not None:
                todo.append((at.v_proj, MIN_ROWS))
            swapped += [(m, min(r, n)) for m, r in todo]
        check = []
        hooks = []
        if not _state["checked"]:
            for want in (True, False):
                i = next(i for i, l in enumerate(self.layers) if bool(l.sliding_attention) == want)
                hooks.append(self.layers[i].register_forward_pre_hook(
                    lambda m, args, kw, i=i: check.append([i, kw["x"].clone(), kw["freqs_cis"], None]), with_kwargs=True))
                hooks.append(self.layers[i].register_forward_hook(
                    lambda m, args, out: check[-1].__setitem__(3, out[0].clone())))
        try:
            for m, r in swapped:
                m.forward = rows_linear(m, r)
            g4.optimized_attention_for_device = pick_padded
            res = stock(self, x, attention_mask=attention_mask[:, pad:], embeds=embeds[:, pad:], num_tokens=num_tokens,
                        intermediate_output=intermediate_output, final_layer_norm_intermediate=final_layer_norm_intermediate,
                        dtype=dtype, position_ids=torch.arange(pad, n, device=embeds.device).unsqueeze(0))
        finally:
            g4.optimized_attention_for_device = pick
            for m, _ in swapped:
                m.__dict__.pop("forward", None)
            for h in hooks:
                h.remove()
        if not _state["checked"]:
            _state["checked"] = True
            freqs = self.compute_freqs_cis(torch.arange(n, device=embeds.device).unsqueeze(0), embeds.device, dtype=embeds.dtype)
            for i, inp, _, got in check:
                ref = self.layers[i](x=_front(inp, n, 1), attention_mask=mask, freqs_cis=freqs)[0][:, pad:]
                if not torch.equal(ref, got):
                    _state["ok"] = False
                    logging.warning("ltx_te_real_rows: SELF-CHECK FAILED in layer %d (%d of %d values, max diff %.3g): switched off, "
                                    "prompts run with their padding", i, int((ref != got).sum()), ref.numel(), float((ref - got).abs().max()))
                    return old()
            logging.info("ltx_te_real_rows: %d of %d tokens computed, layers %s equal to the padded ones", n - pad, n, [c[0] for c in check])
        return res

    g4.Gemma4Transformer.forward = forward
    logging.info("ltx_te_real_rows: LTX text encoder computes the prompt's own tokens only")


if os.environ.get("LTX_TE_REAL_ROWS", "1") == "1":
    try:
        _install()
    except Exception as e:  # never break startup
        logging.warning("ltx_te_real_rows: not enabled: %s", e)
