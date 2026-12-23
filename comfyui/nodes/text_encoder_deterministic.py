"""text_encoder_deterministic: text encoders run with torch.use_deterministic_algorithms(True) (PyTorch then tells rocBLAS not to use atomics).
HunyuanVideo 1.5's Qwen2.5-VL encoder runs fp32 GEMMs that rocBLAS splits over K with atomic adds: the same prompt encoded twice
differs (first at layer 0 q_proj, up to 4e-4 at the output), so the same seed gives a different clip every run. Only the encode
call is switched; the diffusion model and ComfyUI's non-blocking copies (which --deterministic disables) are untouched. TE_DETERMINISTIC=0 disables."""
import logging
import os
import torch
import comfy.sd
NODE_CLASS_MAPPINGS = {}
orig = comfy.sd.CLIP.encode_from_tokens


def encode_from_tokens(self, *a, **kw):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return orig(self, *a, **kw)
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=True)


if os.environ.get("TE_DETERMINISTIC", "1") == "1":
    comfy.sd.CLIP.encode_from_tokens = encode_from_tokens
    logging.info("text_encoder_deterministic: text encoders run with deterministic algorithms")
