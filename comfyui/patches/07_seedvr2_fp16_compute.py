# SeedVR2 7B in fp16: the text tokens' residual stream reaches 1.1e5 (fp16 tops out at 65504), goes inf at block 4
# and every frame comes out black. Keep the residual stream (and norms, modulation, gates) in fp32 and run only the
# matmuls and attention in fp16. bf16/fp32 compute is untouched. 9 frames 512x384 and 21 frames 1536x1152 match
# fp32 compute at the fp32-vs-fp32 noise floor (64 dB); 21 frames 1536x1152 DiT 23 s instead of 38 s.
p = "/comfyui/comfy/ldm/seedvr/model.py"
s = open(p).read()
a = ("        vid_attn, txt_attn = self._norm_ada_in(self.attn_norm, vid, txt, \"attn\", ada_kwargs)\n"
     "        vid_attn, txt_attn = self.attn(vid_attn, txt_attn, vid_shape, txt_shape, cache)\n")
b = ("        emb = self.emb_in(timestep, device=vid.device, dtype=vid.dtype)\n"
     "\n"
     "        for i, block in enumerate(self.blocks):\n")
c = "        if self.vid_out_norm:\n            vid = self.vid_out_norm(vid)\n"
d = "    def _chunked_mlp(\n"
assert s.count(a) == 1 and s.count(b) == 1 and s.count(c) == 1 and s.count(d) == 1, "SeedVR2 block code changed upstream"
s = s.replace(d, '''    def _forward_fp16_compute(self, vid, txt, vid_shape, txt_shape, cache, ada_kwargs):
        """vid/txt/emb arrive in fp32; only the matmuls and attention run in fp16."""
        h = torch.float16
        vid_attn, txt_attn = self.attn_norm(vid, txt)
        vid_attn, txt_attn = self.ada(vid_attn, txt_attn, layer="attn", mode="in", **ada_kwargs)
        vid_attn, txt_attn = self.attn(vid_attn.to(h), txt_attn.to(h), vid_shape, txt_shape, cache)
        vid_attn, txt_attn = self.ada(vid_attn.float(), txt_attn.float(), layer="attn", mode="out", **ada_kwargs)
        vid_attn, txt_attn = (vid_attn + vid), (txt_attn + txt)

        vid_mlp, txt_mlp = self.mlp_norm(vid_attn, txt_attn)
        vid_mlp, txt_mlp = self.ada(vid_mlp, txt_mlp, layer="mlp", mode="in", **ada_kwargs)
        if not self.mlp.vid_only:
            txt_mlp = txt_mlp.to(h)
        vid_mlp, txt_mlp = self._chunked_mlp(vid_mlp.to(h), txt_mlp)
        vid_mlp, txt_mlp = self.ada(vid_mlp.float(), txt_mlp.float(), layer="mlp", mode="out", **ada_kwargs)
        return (vid_mlp + vid_attn), (txt_mlp + txt_attn), vid_shape, txt_shape

''' + d, 1)
s = s.replace(a, '''        if getattr(self, "fp16_compute", False):
            return self._forward_fp16_compute(vid, txt, vid_shape, txt_shape, cache, ada_kwargs)
''' + a, 1)
s = s.replace(b, b.replace("        for i, block", '''        # fp16 compute: the residual stream stays fp32 (see _forward_fp16_compute)
        fp16_compute = vid.dtype == torch.float16
        for block in self.blocks:
            block.fp16_compute = fp16_compute
        if fp16_compute:
            vid, txt, emb = vid.float(), txt.float(), emb.float()

        for i, block'''), 1)
s = s.replace(c, '''        if fp16_compute:
            vid = vid.half()
''' + c, 1)
open(p, "w").write(s)
print("patched SeedVR2 fp16 compute with an fp32 residual stream")
