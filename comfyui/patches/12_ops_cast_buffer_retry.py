# comfy.ops.cast_bias_weight: with more than two offload streams (--async-offload N, N > 2) the largest weight's cast
# buffer lives on one stream only, and when the round robin hands that weight another stream the code retried just
# once, so with 4 streams the retry could land on a third stream without the buffer and crash
# ('NoneType' object has no attribute 'dim' in interpret_gathered_like). Retry through all the streams instead.
# Only which stream and buffer a weight is copied through changes, not the bytes, so the output is unchanged.
p = "/comfyui/comfy/ops.py"
s = open(p).read()
old = """        if cast_buffer is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
"""
new = """        tries = 1
        while cast_buffer is None and tries < max(2, comfy.model_management.NUM_STREAMS):
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
            tries += 1
"""
assert s.count(old) == 1, "cast_bias_weight's cast buffer retry changed upstream"
open(p, "w").write(s.replace(old, new))
print("patched: cast buffer retry over all offload streams")
