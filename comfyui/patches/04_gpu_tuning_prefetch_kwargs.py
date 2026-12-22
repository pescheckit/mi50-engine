# GPU-Tuning wraps comfy.model_prefetch.prefetch_queue_pop, which only runs when a model is streamed because it is
# larger than its card (video). ComfyUI v0.49 added a malloc_close_scope argument the wrapper rejects: pass it on.
p = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/patches/textgen/resident_graph.py"
s = open(p).read()
pairs = [
    ("                           enable_graph=False, generator=None, malloc_scope=None):\n",
     "                           enable_graph=False, generator=None, malloc_scope=None, **kwargs):\n"),
    ("            return original(queue, device, module, dtype, core, enable_graph,\n                            generator, malloc_scope)\n",
     "            return original(queue, device, module, dtype, core, enable_graph,\n                            generator, malloc_scope, **kwargs)\n"),
    ("        return original(queue, device, module, dtype, graphed_core, False,\n                        generator, malloc_scope)\n",
     "        return original(queue, device, module, dtype, graphed_core, False,\n                        generator, malloc_scope, **kwargs)\n"),
]
n = {0: 1, 1: 2, 2: 1}
for i, (a, b) in enumerate(pairs):
    assert s.count(a) == n[i], ("prefetch_queue_pop wrapper changed upstream", i, s.count(a))
    s = s.replace(a, b)
open(p, "w").write(s)
print("patched GPU-Tuning prefetch_queue_pop")
