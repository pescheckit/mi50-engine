"""A model that makes room for another one leaves the card faster, and comes back faster.

- `ModelPatcher.partially_unload` pinned every weight it took off the card (cudaHostRegister). A weight that lives in its
  safetensors file doesn't need that: the next load unpins it and reads the file again. Qwen-Image's text encoder and
  transformer do not fit on a card together, so every new prompt paid 1.3-5 s for it. Weights that stay in RAM while the
  model runs are still pinned, by `ModelPatcher.load`, which streams them from there.
- Loads read their file with 8 threads through 512 MB of pinned memory instead of 4 through 128 MB: the text encoder is
  back in 0.6 instead of 1.6 s.
MI50_UNLOAD_PIN=1 pins as before.
"""
ROOT = "/comfyui/comfy/"


def edit(path, pairs):
    s = open(ROOT + path).read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:80], s.count(a))
        s = s.replace(a, b)
    open(ROOT + path, "w").write(s)


edit("model_patcher.py", [
    ("""    def unpin_weight(self, key):
        if key in self.pinned:
""", """    def pin_unloaded_weight(self, key):
        # A weight that lives in its file is read from there again (mi50-engine patch 17).
        from comfy import mi50_fast_load
        weight, _, _ = get_key_weight(self.model, key)
        if os.environ.get("MI50_UNLOAD_PIN") == "1" or mi50_fast_load.file_slice(weight) is None:
            self.pin_weight_to_device(key)

    def unpin_weight(self, key):
        if key in self.pinned:
"""),
    ("""                        for param in params:
                            self.pin_weight_to_device(key_param_name_to_key(n, param))
""", """                        for param in params:
                            self.pin_unloaded_weight(key_param_name_to_key(n, param))
"""),
    ("import comfy.model_management\n", "import os\nimport comfy.model_management\n"),
])
edit("model_management.py", [("budget = min(128 * 1024 * 1024, MAX_PINNED_MEMORY", "budget = min(512 * 1024 * 1024, MAX_PINNED_MEMORY"),
                             ("capped at 128 MiB.", "capped at 512 MiB.")])
edit("memory_management.py", [("def move_modules_reading_files(modules, device, max_staged_bytes, workers=4):",
                               "def move_modules_reading_files(modules, device, max_staged_bytes, workers=8):")])
print("17: weights in a file are not pinned when they leave the card, 8 readers")
