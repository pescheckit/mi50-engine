#!/usr/bin/env python3
"""Are two ComfyUI outputs the same? compare.py A B

Images (png, jpg, webp): identical or not, max difference per channel (0-255), PSNR.
Videos (mp4, webm): the same per frame, worst frame reported; needs PyAV (`av`, in the ComfyUI image).
Latents and tensors (.latent, .safetensors): torch.equal and max difference per tensor; needs torch.
A speed change should give "identical". For scale: two fp32 runs of SeedVR2 differ at about 64 dB.
"""
import math, os, sys

import numpy as np


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def frames(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mp4", ".webm", ".mov", ".mkv"):
        import av
        with av.open(path) as c:
            return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    from PIL import Image
    return [np.asarray(Image.open(path).convert("RGB"))]


def tensors(path):
    from safetensors.torch import load_file
    return load_file(path)


def main(a, b):
    if os.path.splitext(a)[1].lower() in (".latent", ".safetensors"):
        import torch
        ta, tb = tensors(a), tensors(b)
        same = True
        for k in sorted(set(ta) | set(tb)):
            if k not in ta or k not in tb or ta[k].shape != tb[k].shape:
                print(f"{k}: missing or different shape"); same = False; continue
            eq = torch.equal(ta[k], tb[k]); same &= eq
            d = (ta[k].float() - tb[k].float()).abs().max().item()
            print(f"{k} {tuple(ta[k].shape)}: identical {eq}, max diff {d:g}")
        print("IDENTICAL" if same else "DIFFERENT"); return 0 if same else 1
    fa, fb = frames(a), frames(b)
    if len(fa) != len(fb) or fa[0].shape != fb[0].shape:
        print(f"different size: {len(fa)} x {fa[0].shape} against {len(fb)} x {fb[0].shape}"); return 1
    worst = min(range(len(fa)), key=lambda i: psnr(fa[i], fb[i]))
    maxd = max(int(np.abs(x.astype(int) - y.astype(int)).max()) for x, y in zip(fa, fb))
    same = maxd == 0
    print(f"{len(fa)} frame(s) {fa[0].shape[1]}x{fa[0].shape[0]}: max diff {maxd}/255, "
          f"worst PSNR {psnr(fa[worst], fb[worst]):.1f} dB (frame {worst})")
    print("IDENTICAL" if same else "DIFFERENT"); return 0 if same else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
