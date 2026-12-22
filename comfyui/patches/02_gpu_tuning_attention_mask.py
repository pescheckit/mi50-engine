# GPU-Tuning's attention wrapper takes no positional mask, but Lumina-class models (Z-Image, Ming-Image) pass one:
# "gfx906_attention_containers() takes 4 positional arguments but 5 were given". Forward it; for text-to-image the
# mask is None, so these models stay on the hip kernel. Fails the build if upstream changes the line.
p = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/gpu_tuning.py"
s = open(p).read()
old = """    def gfx906_attention_containers(q, k, v, heads, **kwargs):
        return gfx906_attention(q.take(), k.take(), v.take(), heads, **kwargs)"""
new = """    def gfx906_attention_containers(q, k, v, heads, mask=None, *args, **kwargs):
        return gfx906_attention(q.take(), k.take(), v.take(), heads, mask, *args, **kwargs)"""
assert s.count(old) == 1, "gfx906_attention_containers changed upstream"
open(p, "w").write(s.replace(old, new))
print("patched gfx906_attention_containers")
