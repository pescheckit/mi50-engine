# 16-bit models straight from their file to the card: comfy/mi50_fast_load.py (lib/) in the three places where the
# legacy loader copies a whole model on one thread, and in DisTorch2's load loop. Needs patch 14. Same bytes.
def edit(p, pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, f"{p}: changed upstream: {old[:70]!r} ({s.count(old)})"
        s = s.replace(old, new)
    open(p, "w").write(s)


C = "/comfyui/comfy/"
edit(C + "model_base.py", [(
    "        m, u = self.diffusion_model.load_state_dict(to_load, strict=False, assign=assign)\n        if len(m) > 0:\n            logging.warning(\"unet missing",
    "        from comfy import mi50_fast_load\n        m, u = mi50_fast_load.load_state_dict(self.diffusion_model, to_load, assign)\n        if len(m) > 0:\n            logging.warning(\"unet missing")])
edit(C + "sd1_clip.py", [(
    "        return self.transformer.load_state_dict(sd, strict=False, assign=getattr(self, \"can_assign_sd\", False))",
    "        from comfy import mi50_fast_load\n        return mi50_fast_load.load_state_dict(self.transformer, sd, getattr(self, \"can_assign_sd\", False))")])
edit(C + "text_encoders/lt.py", [(
    "                missing, unexpected = component.load_state_dict(component_sd, strict=False, assign=getattr(self, \"can_assign_sd\", False))",
    "                from comfy import mi50_fast_load\n                missing, unexpected = mi50_fast_load.load_state_dict(component, component_sd, getattr(self, \"can_assign_sd\", False))")])
# Unloading: no copy back from the card when the original is still there.
edit(C + "model_patcher.py", [(
    "                        m.to(device_to)\n                        module_mem += move_weight_functions(m, device_to)",
    "                        mi50_fast_load.go_home(m, device_to)\n                        m.to(device_to)\n                        module_mem += move_weight_functions(m, device_to)"), (
    "                self.model.to(device_to)\n                self.model.device = device_to\n            self.model.model_loaded_weight_memory = 0",
    "                mi50_fast_load.go_home(self.model, device_to)\n                self.model.to(device_to)\n                self.model.device = device_to\n            self.model.model_loaded_weight_memory = 0"), (
    "\nclass ModelPatcher:\n", "\nfrom comfy import mi50_fast_load\n\n\nclass ModelPatcher:\n")])
edit(C + "utils.py", [(
    "    prev = getattr(obj, attrs[-1])\n    prev.data.copy_(value)",
    "    prev = getattr(obj, attrs[-1])\n    prev.__dict__.pop(\"_mi50_home\", None)   # its original no longer matches\n    prev.data.copy_(value)")])
edit("/comfyui/custom_nodes/ComfyUI-MultiGPU/distorch_2.py", [(
    "            loading.sort(reverse=True)\n            for item in loading:\n                module_size, module_name, module_object, params = unpack_load_item(item)\n                if not unpatch_weights and hasattr",
    "            loading.sort(reverse=True)\n            if not unpatch_weights and not force_patch_weights:\n                from comfy import mi50_fast_load\n                mi50_fast_load.distorch_place(self, [unpack_load_item(i)[1:3] for i in loading], device_assignments['block_assignments'], device_to)\n            for item in loading:\n                module_size, module_name, module_object, params = unpack_load_item(item)\n                if not unpatch_weights and hasattr")])
print("patched: 16-bit models read straight from their file")
