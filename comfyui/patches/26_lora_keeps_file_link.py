# After a LoRA a weight gets its link to the model file back (mi50_fast_load.home), so the next picture without the LoRA packs its
# weights again and runs the fused block. Stock copies every patched weight from the card to RAM and puts that copy back; now the
# original in the file is the backup: same bytes, and the copy is gone. Needs patch 15.
p = "/comfyui/comfy/model_patcher.py"
s = open(p).read()
old = "(weight.to(device=self.offload_device, copy=inplace_update), inplace_update)"
assert s.count(old) == 1, "model_patcher.py changed upstream: backup"
s = s.replace(old, "(mi50_fast_load.backup(weight, self.offload_device, inplace_update), inplace_update)")
for key in ("k", "key"):
    old = f"comfy.utils.set_attr_param(self.model, {key}, bk.weight)\n"
    n = s.count(old)
    assert n == (1 if key == "k" else 2), f"model_patcher.py changed upstream: restore {key} ({n})"
    i = s.index(old)   # for "key": partially_unload; the second one belongs to the dynamic loader
    indent = " " * (i - s.rindex("\n", 0, i) - 1)
    s = s[:i] + old + f"{indent}mi50_fast_load.set_home(self.model, {key}, bk.weight)\n" + s[i + len(old):]
open(p, "w").write(s)
print("patched: weights find their file again after a LoRA")
