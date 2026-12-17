#!/usr/bin/env python3
"""Build a GGUF whose MoE experts come from one file and dense weights from another, copied raw (no requantizing).

Why: Ruby reads Q8_0 dense matrices directly in its prefill GEMMs, but converts every other type to int8 again for
each 1024-token prompt chunk. Our Q4_K_M file has its dense projections (attention, GDN out, shared expert,
hyper-connections) in Q4_K / Q6_K / BF16, so each chunk converts ~2.8B weights. Taking those from the Q8_0 file
keeps the experts byte-identical, makes the dense part more precise, and costs ~1.5 GB VRAM.

hybrid.py EXPERTS.gguf DENSE.gguf OUT.gguf [--dry-run]
Needs gguf-py (pip install gguf numpy).
"""
import argparse, re, sys
import gguf

# dense weights to take from DENSE.gguf (per layer), when it has them as Q8_0
SWAP = re.compile(r"^blk\.\d+\.(attn_(q|k|v|output|qkv_gate)|ssm_out|ssm_beta_alpha|ffn_(gate|up|down)_shexp|"
                  r"hc_(attn|ffn)_(up|down_inject))\.weight$")
p = argparse.ArgumentParser(); p.add_argument("experts"); p.add_argument("dense"); p.add_argument("out")
p.add_argument("--dry-run", action="store_true"); a = p.parse_args()

src, dns = gguf.GGUFReader(a.experts), gguf.GGUFReader(a.dense)
dense = {t.name: t for t in dns.tensors}
arch = src.fields["general.architecture"].contents()
w = gguf.GGUFWriter(a.out, arch=arch)
for f in src.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    sub = f.types[1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), f.types[0], sub)
w.add_string("general.hybrid", f"experts from {a.experts.rsplit('/', 1)[-1]}, dense Q8_0 from {a.dense.rsplit('/', 1)[-1]}")

moved = before = after = 0; out = []
for t in src.tensors:
    d = dense.get(t.name)
    take = SWAP.match(t.name) and d is not None and d.tensor_type == gguf.GGMLQuantizationType.Q8_0 \
        and list(d.shape) == list(t.shape) and t.tensor_type != gguf.GGMLQuantizationType.Q8_0
    use = d if take else t
    if take:
        moved += 1; before += t.n_bytes; after += d.n_bytes
    out.append(use)   # raw copy, as gguf-py's gguf_new_metadata.py does
    w.add_tensor_info(use.name, use.data.shape, use.data.dtype, use.data.nbytes, use.tensor_type)
print(f"{moved} tensors from the Q8_0 file: {before/2**30:.2f} -> {after/2**30:.2f} GiB", flush=True)
if a.dry_run:
    sys.exit(0)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for i, t in enumerate(out):
    w.write_tensor_data(t.data)
    if i % 200 == 0: print(f"{i}/{len(out)}", flush=True)
w.close()
print("wrote", a.out)
