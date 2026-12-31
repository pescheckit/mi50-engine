"""Patch 16's attention kernel against the stock one, bit for bit, on ragged and full shapes, with the time of each.

Run inside the ComfyUI image on a free card: python attn_equal.py
"""
import sys
import time

import torch

sys.path.insert(0, "/comfyui/custom_nodes/ComfyUI-GPU-Tuning")
from kernels.hip import attention as A   # noqa: E402

assert A.available(), "the attention library did not load"
SHAPES = [(1, 4096, 4160, 32), (1, 1024, 4160, 32), (1, 4096, 4097, 32), (1, 1025, 1, 32), (1, 1100, 15, 4), (1, 1024, 17, 32),
          (1, 1500, 63, 8), (1, 2048, 65, 32), (2, 1024, 1111, 16), (1, 4173, 4173, 30), (1, 2304, 2399, 32), (1, 1152, 9300, 32),
          (3, 1031, 200, 5), (1, 6144, 6300, 32)]
A.SG_KEYS = 1   # every shape through the new kernel
bad = 0
for n, (b, sq, sk, h) in enumerate(SHAPES):
    torch.manual_seed(n)
    q, k, v = (torch.randn(b, s, h, 128, device="cuda", dtype=torch.float32).mul(m).half() for s, m in ((sq, 1.5), (sk, 1.5), (sk, 3)))
    out, ms = [], []
    for rows in (1 << 30, 1):
        A.SG_ROWS = rows
        A.attention_fwd(q, k, v)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(4):
            r = A.attention_fwd(q, k, v)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t) * 250)
        out.append(r)
    same = torch.equal(out[0].view(torch.int16), out[1].view(torch.int16))
    bad += not same
    print(f"B{b} Q{sq} K{sk} H{h}: {ms[0]:.2f} -> {ms[1]:.2f} ms, {'identical' if same else 'DIFFERENT'}", flush=True)
print("PASS" if not bad else f"FAIL: {bad} shapes differ")
sys.exit(bool(bad))
