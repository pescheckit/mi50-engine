# SaveVideo, after patch 11: the frames are prepared (8-bit conversion, VideoFrame, RGB -> the encoder's pixel format)
# on a thread of their own while x264 encodes the ones before them. Same frames in the same order into the same encoder,
# so the mp4 is byte-identical. At most 32 frames wait. Without alpha and at 8 bits only; MI50_SAVE_THREAD=0 keeps the
# plain loop. Fails the build if upstream (or patch 11) changes the loop.
import sys
p = sys.argv[1] if len(sys.argv) > 1 else "/comfyui/comfy_api/latest/_input_impl/video_types.py"
s = open(p).read()
old = """            for i, frame in enumerate(self.__components.images):
                if save_alpha and self.__components.alpha is not None:
                    frame = torch.cat("""
new = """            dst_colorspace_8 = BT709_NCL if color_space == "sRGB" else BT2020_NCL if color_space in HDR_COLOR_TRANSFERS else None

            def _prepared():
                # mi50-engine: (frame * 255).clamp(0, 255).byte() and the reformat, ahead of the encoder on one thread
                import queue
                import threading
                images, q, stop = self.__components.images, queue.Queue(32), threading.Event()

                def put(x):
                    while not stop.is_set():
                        try:
                            return q.put(x, timeout=0.2)
                        except queue.Full:
                            pass

                def work():
                    try:
                        with torch.inference_mode():
                            f32 = u8 = None
                            for a in range(0, images.shape[0], 16):
                                c = images[a:a + 16, ..., :3]
                                if f32 is None or f32.shape != c.shape or f32.dtype != c.dtype:
                                    f32 = torch.empty(c.shape, dtype=c.dtype, device=c.device)
                                    u8 = torch.empty(c.shape, dtype=torch.uint8, device=c.device)
                                torch.mul(c, 255, out=f32)
                                u8.copy_(f32.clamp_(0, 255))
                                for row in u8.cpu().numpy():
                                    if stop.is_set():
                                        return
                                    put(av.VideoFrame.from_ndarray(row, format="rgb24").reformat(
                                        format=pix_fmt, dst_colorspace=dst_colorspace_8))
                        put(None)
                    except BaseException as e:
                        put(e)
                th = threading.Thread(target=work, name="save-video-frames", daemon=True)
                th.start()
                try:
                    while (x := q.get()) is not None:
                        if isinstance(x, BaseException):
                            raise x
                        yield x
                finally:
                    stop.set()
                    th.join()

            _threaded = not save_alpha and not high_bit_depth and os.environ.get("MI50_SAVE_THREAD", "1") == "1"
            if _threaded:
                for frame in _prepared():
                    if color_space is not None:
                        set_video_color_properties(frame, color_space)
                    output.mux(video_stream.encode(frame))

            for i, frame in enumerate(() if _threaded else self.__components.images):
                if save_alpha and self.__components.alpha is not None:
                    frame = torch.cat("""
assert s.count(old) == 1, "VideoFromComponents.save_to changed upstream"
s = s.replace(old, new)
if "\nimport os\n" not in s:
    s = "import os\n" + s if not s.startswith("from __future__") else s.replace("\n", "\nimport os\n", 1)
open(p, "w").write(s)
print("patched: SaveVideo prepares its frames on a thread")
