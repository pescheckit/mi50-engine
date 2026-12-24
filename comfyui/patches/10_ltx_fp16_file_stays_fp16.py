# LTX's model classes list only bf16 and fp32 as inference dtypes, so on gfx906 (no bf16 compute) ComfyUI stores an
# LTX transformer in bf16 parameters (manual cast fp32, or fp16 with ModelComputeDtype) whatever the file holds, and
# every Linear casts its weight bf16 -> fp16 on every call. Let an LTX file that is stored in fp16
# (tools/convert_ltx_fp16.py) keep fp16 parameters: unet_dtype fp16, no manual cast. Files in bf16 load as before.
# The fp16 file holds exactly the values the per-call cast produced, so the computation is bitwise the same.
# Fails the build if upstream changes the line.
p = "/comfyui/comfy/sd.py"
s = open(p).read()
# (load_diffusion_model_state_dict, the UNETLoader path; the checkpoint loader has the first three lines too)
old = """    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None

    if dtype is None:
"""
new = """    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None
    # mi50-engine: an LTX transformer stored in fp16 stays fp16 (its class lists only bf16/fp32)
    if (weight_dtype == torch.float16 and torch.float16 not in unet_weight_dtype
            and type(model_config).__name__ in ("LTXV", "LTXAV")):
        unet_weight_dtype.insert(0, torch.float16)

    if dtype is None:
"""
assert s.count(old) == 1, "load_diffusion_model_state_dict changed upstream"
open(p, "w").write(s.replace(old, new))
print("patched: fp16 LTX files stay fp16")
