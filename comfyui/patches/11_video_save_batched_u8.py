# SaveVideo (VideoFromComponents.save_to): the 8-bit path turned each frame into bytes with its own
# (frame * 255).clamp(0, 255).byte() on the CPU: three fresh 5 MB tensors a frame, and for a 121-frame 896x512 clip
# 2.7 s of the ~4-5 s the node takes (x264 itself ~1 s). Do the same expression on 16 frames at a time and hand the
# encoder the rows one by one: the same elementwise float32 arithmetic, so the same bytes go to the encoder and the
# mp4 is byte-identical (checked with cmp). 0.07 s for the whole clip. The alpha and high-bit-depth paths are
# unchanged. Fails the build if upstream changes the loop.
p = "/comfyui/comfy_api/latest/_input_impl/video_types.py"
s = open(p).read()
old_loop = """            # Encode video
            for i, frame in enumerate(self.__components.images):
"""
new_loop = """            # Encode video
            # mi50-engine: 8-bit frames converted 16 at a time (same expression per element, same bytes)
            _u8_rows = {}

            def _u8(i, frame):
                if save_alpha and self.__components.alpha is not None:
                    return (frame * 255).clamp(0, 255).byte().cpu().numpy()
                if i not in _u8_rows:
                    _u8_rows.clear()
                    chunk = self.__components.images[i:i + 16]
                    if not save_alpha:
                        chunk = chunk[..., :3]
                    rows = (chunk * 255).clamp(0, 255).byte().cpu().numpy()
                    for j in range(rows.shape[0]):
                        _u8_rows[i + j] = rows[j]
                return _u8_rows.pop(i)

            for i, frame in enumerate(self.__components.images):
"""
old_conv = """                    img = (frame * 255).clamp(0, 255).byte().cpu().numpy()
                    frame = av.VideoFrame.from_ndarray(img, format='rgba' if save_alpha else 'rgb24')
"""
new_conv = """                    img = _u8(i, frame)
                    frame = av.VideoFrame.from_ndarray(img, format='rgba' if save_alpha else 'rgb24')
"""
assert s.count(old_loop) == 1 and s.count(old_conv) == 1, "VideoFromComponents.save_to changed upstream"
s = s.replace(old_loop, new_loop).replace(old_conv, new_conv)
open(p, "w").write(s)
print("patched: SaveVideo converts 8-bit frames in batches")
