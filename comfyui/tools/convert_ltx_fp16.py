# Write an fp16 copy of an LTX-2.5 transformer file that loads, in fp16 parameters, to exactly the bits today's
# bf16 load + per-call fp16 cast computes with:
#   BF16 tensors -> .to(float16)                 (round to nearest even; what comfy.ops does per call today)
#   F32 tensors  -> .to(bfloat16).to(float16)    (today they sit in bf16 parameters, then are cast to fp16)
# Tensors that would not live in unet-dtype parameters must be listed in KEEP (check_fp16_storage.py part 2 lists
# them; for ComfyUI v0.49.0's LTXAVModel there are none). Streams one tensor at a time: memory stays at the largest
# tensor, not the file. Metadata is kept, plus a note of the conversion.
# usage: python convert_ltx_fp16.py IN.safetensors OUT.safetensors [--only N]   (--only: first N tensors, for tests)
import json
import os
import struct
import sys

import torch
from safetensors import safe_open

KEEP = set()
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def convert(t, name):
    if name in KEEP:
        return t
    if t.dtype == torch.bfloat16:
        return t.to(torch.float16)
    if t.dtype == torch.float32:
        return t.to(torch.bfloat16).to(torch.float16)
    if t.dtype == torch.float16:
        return t
    raise ValueError(f"{name}: {t.dtype} not expected in this file")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    only = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
    with open(src, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    meta = dict(header.pop("__metadata__", {}))
    names = list(header)[:only] if only else list(header)
    meta["mi50_engine_conversion"] = "bf16->fp16 round-to-nearest-even; f32->bf16->fp16 (as loaded into bf16, cast per call)"
    out_header, off = {}, 0
    for k in names:
        dt = "F16" if k not in KEEP else header[k]["dtype"]
        size = 2 if dt == "F16" else {"BF16": 2, "F32": 4}[dt]
        numel = 1
        for s in header[k]["shape"]:
            numel *= s
        out_header[k] = {"dtype": dt, "shape": header[k]["shape"], "data_offsets": [off, off + numel * size]}
        off += numel * size
    out_header["__metadata__"] = meta
    hb = json.dumps(out_header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = dst + ".part"
    with safe_open(src, framework="pt", device="cpu") as f, open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(hb)))
        out.write(hb)
        for i, k in enumerate(names):
            t = convert(f.get_tensor(k), k).contiguous()
            want = DT[out_header[k]["dtype"]]
            assert t.dtype == want and list(t.shape) == out_header[k]["shape"], k
            out.write(t.view(torch.uint8).numpy().tobytes() if t.dim() else t.reshape(1).view(torch.uint8).numpy().tobytes())
            if i % 200 == 0:
                print(f"{i}/{len(names)} {k}", flush=True)
    os.replace(tmp, dst)
    print("wrote", dst)


if __name__ == "__main__":
    main()
