# hip_attn: launch heads fastest (blockIdx.x = b*H+h, blockIdx.y = query tile). Resident blocks then share the same
# key rows across heads instead of all walking one head whose rows are H*D*2 bytes apart. Only block order changes:
# output is bitwise identical (torch.equal, dense + sparse). S=14080/H=32: 1.45x, S=32640: 2.08x, images +0.6-1.2%.
p = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/arch/gfx906/kernels/hip_attn.cu"
s = open(p).read()
edits = [
    ("    const int bh = blockIdx.y;\n    const int b = bh / H, h = bh - b * H;\n    const int sq0 = blockIdx.x * NQ;\n",
     "    const int bh = blockIdx.x;\n    const int qb = blockIdx.y;\n    const int b = bh / H, h = bh - b * H;\n    const int sq0 = qb * NQ;\n"),
    ("    const int row_base = bh * NQB + blockIdx.x;\n", "    const int row_base = bh * NQB + qb;\n"),
    ("    const dim3 grid((SQ + NQ - 1) / NQ, B * H);\n",
     "    if ((SQ + NQ - 1) / NQ > 65535) return -2;\n    const dim3 grid(B * H, (SQ + NQ - 1) / NQ);\n"),
    ("    const dim3 grid(NQB, B * H);\n", "    if (NQB > 65535) return -2;\n    const dim3 grid(B * H, NQB);\n"),
]
for old, new in edits:
    assert s.count(old) == 1, ("hip_attn.cu grid/block mapping changed upstream", old)
    s = s.replace(old, new)
assert "blockIdx.x" in s and s.count("blockIdx.") == 2, "unexpected blockIdx use in hip_attn.cu"
open(p, "w").write(s)
print("patched hip_attn.cu: heads-fastest grid")
