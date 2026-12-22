# Video VAE next to a big text encoder (LTX-2.5: Gemma 24 GiB and the fp32 VAE on one card): ComfyUI frees only what the
# VAE's estimate asks for and unloads the encoder partially. The LTX estimate is ~2 GiB short of the real fp32 peak
# (6.6 GiB per 512/64 tile, estimate 4.7) and the partial unload leaves the card fragmented, so the decode runs out of
# memory. When a video VAE does not fit next to the other models on its card, unload those completely first. Output
# is unchanged (bit-identical to a decode on an emptied card); if it fits, nothing is unloaded, as before.
p = "/comfyui/comfy/sd.py"
s = open(p).read()
a = "    def decode_tiled_(self, samples, tile_x=64, tile_y=64, overlap = 16):\n"
b = "model_management.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)"
assert s.count(a) == 1 and s.count(b) == 5, ("VAE load calls changed upstream", s.count(a), s.count(b))
s = s.replace(a, '''    def _video_vae_make_room(self, memory_required):
        """pescheck: a video VAE that does not fit next to the other models on its card unloads them completely."""
        if self.latent_dim != 3 or self.not_video:
            return
        need = memory_required + max(0, self.patcher.model_size() - self.patcher.loaded_size()) + model_management.extra_reserved_memory()
        if model_management.get_free_memory(self.device) >= need:
            return
        keep = [m for m in model_management.current_loaded_models if m.model is self.patcher]
        logging.info("Video VAE: unloading the other models on %s before it runs", self.device)
        model_management.free_memory(1e32, self.device, keep_loaded=keep)

''' + a)
s = s.replace(b, "self._video_vae_make_room(memory_used); " + b)
open(p, "w").write(s)
print("patched video VAE to unload the other models on its card when it does not fit")
