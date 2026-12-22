# SeedVR2 VAE: ComfyUI takes a channels_last_3d path for fp16 that only pays off with comfy_kitchen's kernels
# (CUDA, RDNA3/4). On gfx906 kitchen has no HIP backend, so every conv3d ran in that layout on MIOpen and the memory
# planner assumed the kitchen footprint, ran out of memory and fell back to slow tiles. Take ByteDance's NCDHW path
# and ComfyUI's own plain-path memory factors there: 21 frames at 1536x1152 encode+decode 200 s instead of 15+ min.
p = "/comfyui/comfy/ldm/seedvr/vae.py"
s = open(p).read()
a = "    return x.is_cuda and x.dtype == torch.float16 and x.dim() == 5\n"
b = "    return 1 if dtype == torch.float16 else factor * dtype.itemsize / 2\n"
c = "_CL = torch.channels_last_3d\n"
assert s.count(a) == 1 and s.count(b) == 1 and s.count(c) == 1, "seedvr vae layout code changed upstream"
s = s.replace(c, c + "from comfy_kitchen.registry import registry as _ck_registry\n"
                      "_CK_LAYOUT_OK = torch.version.hip is None or _ck_registry.is_available(\"hip\")\n")
s = s.replace(a, "    return _CK_LAYOUT_OK and x.is_cuda and x.dtype == torch.float16 and x.dim() == 5\n")
s = s.replace(b, "    return 1 if (dtype == torch.float16 and _CK_LAYOUT_OK) else factor * dtype.itemsize / 2\n")
open(p, "w").write(s)
print("patched SeedVR2 VAE layout for gfx906")
