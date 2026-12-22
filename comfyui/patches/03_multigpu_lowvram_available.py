# ComfyUI-MultiGPU (archived at its last commit) replaces ComfyUI's global load_models_gpu and imports
# lowvram_available, which ComfyUI v0.49 removed (partial loading is always available there). Without this, any
# model larger than its card fails to load in every workflow, with or without a MultiGPU node.
p = "/comfyui/custom_nodes/ComfyUI-MultiGPU/distorch_2.py"
s = open(p).read()
old = "            from comfy.model_management import VRAMState, vram_state, lowvram_available, MIN_WEIGHT_MEMORY_RATIO\n"
new = ("            from comfy.model_management import VRAMState, vram_state, MIN_WEIGHT_MEMORY_RATIO\n"
       "            lowvram_available = getattr(mm, \"lowvram_available\", True)\n")
assert s.count(old) == 1, "ComfyUI-MultiGPU load_models_gpu import changed"
open(p, "w").write(s.replace(old, new))
print("patched ComfyUI-MultiGPU lowvram_available")
