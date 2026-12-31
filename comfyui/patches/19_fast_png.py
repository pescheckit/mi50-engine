"""SaveImage, PreviewImage and the V3 image previews write their PNG with several threads (lib/mi50_fast_png.py).

Same pixels, same text chunks. FAST_PNG=0 writes with Pillow as before.
"""
ROOT = "/comfyui/"


def edit(path, pairs):
    s = open(ROOT + path).read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:80], s.count(a))
        s = s.replace(a, b)
    open(ROOT + path, "w").write(s)


edit("nodes.py", [
    ("img.save(os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=self.compress_level)",
     "comfy.mi50_fast_png.save(img, os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=self.compress_level)"),
    ("import comfy.model_management\n", "import comfy.model_management\nimport comfy.mi50_fast_png\n"),
])
edit("comfy_api/latest/_ui.py", [
    ("            img.save(os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=compress_level)",
     "            from comfy import mi50_fast_png\n"
     "            mi50_fast_png.save(img, os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=compress_level)"),
])
print("19: PNG files are written by several threads")
