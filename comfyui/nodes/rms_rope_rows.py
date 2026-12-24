"""rms_rope_rows: comfy-kitchen's Triton rms_rope (QK RMSNorm + RoPE, used by Qwen-Image 2.1, Z-Image/Lumina, Flux and
others) launches one program of 4 warps per 128-element head vector: 100k tiny programs per call, 3.3-3.7 ms a call
on gfx906 for what is 50 MB of traffic. This runs the same kernel body, line for line, over 8 heads per program with
2 warps (128 lanes, one element each, the reduction layout of the original), so every output is bitwise the same
(checked with torch.equal over 12.7 M values per shape, with outliers): 1.35 -> 0.22 ms (Qwen-Image 2.1 q or k,
4128 x 24 x 128), 1.70 -> 0.27 ms (Z-Image, a view into the fused qkv). RMS_ROPE_ROWS=0 disables."""
import logging
import os
NODE_CLASS_MAPPINGS = {}

ROWS = int(os.environ.get("RMS_ROPE_ROWS_N", "8"))


def install():
    import importlib
    import torch
    import triton
    import triton.language as tl
    K = importlib.import_module("comfy_kitchen.backends.triton.rms_rope")
    from comfy_kitchen._rope_utils import detect_rms_rope_bnhd

    @triton.jit
    def rms_rope_rows_kernel(
        x_ptr, freqs_ptr, scale_ptr, out_ptr, head_dim, n_heads, freqs_batch, freqs_seq,
        stride_x_batch, stride_x_head, stride_x_seq, stride_x_dim,
        stride_out_batch, stride_out_head, stride_out_seq, stride_out_dim,
        stride_freqs_batch, stride_freqs_seq, stride_freqs_dim, stride_freqs_rot, stride_freqs_pair,
        epsilon, compute_dtype: tl.constexpr, norm_dtype: tl.constexpr, block_size: tl.constexpr,
        split_half: tl.constexpr, ROWS: tl.constexpr,
    ):
        # comfy_kitchen rms_rope_kernel's body, unchanged, for ROWS heads of one (batch, seq) position
        batch_idx = tl.program_id(0)
        seq_idx = tl.program_id(2)
        n_pairs = head_dim // 2
        offsets = tl.arange(0, block_size)
        mask = offsets < n_pairs
        full_offsets = tl.arange(0, block_size * 2)
        full_mask = full_offsets < head_dim
        if split_half:
            dim_idx_0 = offsets
            dim_idx_1 = offsets + n_pairs
        else:
            dim_idx_0 = offsets * 2
            dim_idx_1 = offsets * 2 + 1
        scale_0 = tl.load(scale_ptr + dim_idx_0, mask=mask, other=0.0).to(tl.float32)
        scale_1 = tl.load(scale_ptr + dim_idx_1, mask=mask, other=0.0).to(tl.float32)
        freqs_batch_idx = tl.where(freqs_batch == 1, 0, batch_idx)
        freqs_seq_idx = tl.where(freqs_seq == 1, 0, seq_idx)
        freqs_base = (freqs_ptr + freqs_batch_idx * stride_freqs_batch + freqs_seq_idx * stride_freqs_seq
                      + offsets * stride_freqs_dim)
        freqs_00 = tl.load(freqs_base, mask=mask, other=0.0)
        freqs_01 = tl.load(freqs_base + stride_freqs_pair, mask=mask, other=0.0)
        freqs_10 = tl.load(freqs_base + stride_freqs_rot, mask=mask, other=0.0)
        freqs_11 = tl.load(freqs_base + stride_freqs_rot + stride_freqs_pair, mask=mask, other=0.0)
        for r in tl.static_range(ROWS):
            head_idx = tl.program_id(1) * ROWS + r
            if head_idx < n_heads:
                x_base = x_ptr + batch_idx * stride_x_batch + head_idx * stride_x_head + seq_idx * stride_x_seq
                out_base = out_ptr + batch_idx * stride_out_batch + head_idx * stride_out_head + seq_idx * stride_out_seq
                x_full = tl.load(x_base + full_offsets * stride_x_dim, mask=full_mask, other=0.0).to(tl.float32)
                inv_rms = tl.math.rsqrt(tl.sum(x_full * x_full, axis=0) / head_dim + epsilon)
                x_0 = tl.load(x_base + dim_idx_0 * stride_x_dim, mask=mask, other=0.0).to(tl.float32)
                x_1 = tl.load(x_base + dim_idx_1 * stride_x_dim, mask=mask, other=0.0).to(tl.float32)
                x_0 = (x_0 * inv_rms * scale_0).to(norm_dtype).to(compute_dtype)
                x_1 = (x_1 * inv_rms * scale_1).to(norm_dtype).to(compute_dtype)
                out_0 = freqs_00 * x_0 + freqs_01 * x_1
                out_1 = freqs_10 * x_0 + freqs_11 * x_1
                tl.store(out_base + dim_idx_0 * stride_out_dim, out_0, mask=mask)
                tl.store(out_base + dim_idx_1 * stride_out_dim, out_1, mask=mask)

    dtype_map = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
    orig = K._rms_rope

    def _rms_rope(x, freqs_cis, scale, epsilon, split_half, inplace=False):
        head_dim = x.shape[-1] if x.ndim == 4 else 0
        # 2 warps = 128 lanes = one element per lane, the layout (and so the reduction order) of the original
        # launch; any other head size goes to the original
        if x.ndim != 4 or triton.next_power_of_2(head_dim // 2) * 2 != 128:
            return orig(x, freqs_cis, scale, epsilon, split_half, inplace)
        if not scale.is_contiguous():
            scale = scale.contiguous()
        batch, dim1, dim2, _ = x.shape
        bnhd = detect_rms_rope_bnhd(x, freqs_cis)
        if bnhd is None:
            raise ValueError("RMS-RoPE frequencies are not broadcastable to input")
        if bnhd:
            num_heads, seq_len = dim2, dim1
            sxh, sxs, sfs = x.stride(2), x.stride(1), freqs_cis.stride(1)
        else:
            num_heads, seq_len = dim1, dim2
            sxh, sxs, sfs = x.stride(1), x.stride(2), freqs_cis.stride(2)
        out = x if inplace else torch.empty_like(x)
        grid = (batch, triton.cdiv(num_heads, ROWS), seq_len)
        rms_rope_rows_kernel[grid](
            x, freqs_cis, scale, out, head_dim, num_heads, freqs_cis.shape[0], freqs_cis.shape[1 if bnhd else 2],
            x.stride(0), sxh, sxs, x.stride(3),
            out.stride(0), out.stride(2 if bnhd else 1), out.stride(1 if bnhd else 2), out.stride(3),
            freqs_cis.stride(0), sfs, freqs_cis.stride(3), freqs_cis.stride(4), freqs_cis.stride(5),
            epsilon, compute_dtype=dtype_map.get(freqs_cis.dtype, tl.float32),
            norm_dtype=dtype_map.get(x.dtype, tl.float32), block_size=64, split_half=split_half,
            ROWS=ROWS, num_warps=2)
        return out

    K._rms_rope = _rms_rope
    logging.info("rms_rope_rows: comfy-kitchen triton rms_rope runs %d heads per program (same arithmetic)", ROWS)


if os.environ.get("RMS_ROPE_ROWS", "1") == "1":
    try:
        install()
    except Exception as e:  # no triton or no comfy-kitchen triton backend: leave it alone
        logging.warning("rms_rope_rows: not installed: %s", e)
