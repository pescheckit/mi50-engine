#!/usr/bin/env python3
"""Is a faster ComfyUI still making the same images? A few minutes, both image models.

    quality.py --ref DIR --save     make the reference images with the version you trust
    quality.py --ref DIR            make them again with the new version and compare pixel by pixel
    options: --url http://127.0.0.1:8188  --models zimage,qwen-image  --full  --sheet out.png

The prompts are the ones where a broken kernel or lower precision shows first: text, hands, a face, dark gradients,
fine repeated detail, many objects. Default 768x768, Qwen-Image 8 steps instead of 25: enough to compare, not to judge
how good Qwen-Image looks. --full uses the workflow's own size and steps. "identical" is the only pass for a
speed change; anything else prints the PSNR and largest difference, and --sheet puts reference | new | difference x8
next to each other to look at. Exit code 1 when an image differs or fails.
Needs numpy and pillow, so run it in the ComfyUI container:
    docker cp bench/comfyui comfyui:/tmp/bench && docker exec comfyui python /tmp/bench/quality.py --ref /data/output/ref
A run with the same prompt and seed is answered from ComfyUI's cache; that is reported, because it tests nothing:
restart ComfyUI (a new version does that) or use a second instance.
"""
import argparse, io, json, math, os, sys, time, urllib.parse, urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = {
    "text": 'A shop window with a hand-painted sign that reads "OPEN 08:30 - 17:45, FRESH BREAD & COFFEE", street photo',
    "hands": "Close-up photo of two hands tying the laces of a brown leather shoe, all fingers visible, daylight",
    "face": "Studio portrait photo of an elderly fisherman with a grey beard, every hair and wrinkle in focus",
    "dark": "A lighthouse at night under a clear starry sky, long smooth dark blue gradient, faint fog",
    "detail": "Macro photo of a woven wicker basket next to a knitted sweater, fine regular patterns, sharp",
    "many": "Flat lay photo of twelve different kitchen tools arranged in a neat grid on white marble",
}
SETS = {"zimage": list(PROMPTS), "qwen-image": ["text", "hands", "face", "dark"]}


def call(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(url + path, data, {"Content-Type": "application/json"}), timeout=60).read()


def make(url, wf):
    t0 = time.time()
    pid = json.loads(call(url, "/prompt", {"prompt": wf}))["prompt_id"]
    while True:
        h = json.loads(call(url, f"/history/{pid}")).get(pid)
        if h and h["status"].get("status_str") in ("success", "error"):
            break
        time.sleep(0.3)
    sec = time.time() - t0
    if h["status"]["status_str"] != "success":
        raise RuntimeError(next((m[1].get("exception_message", "")[:200] for m in h["status"]["messages"] if m[0] == "execution_error"), "failed"))
    img = [f for o in h["outputs"].values() for f in o.get("images", [])][0]
    q = urllib.parse.urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
    return Image.open(io.BytesIO(call(url, "/view?" + q))).convert("RGB"), sec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--models", default="zimage,qwen-image")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--sheet")
    a = ap.parse_args()
    os.makedirs(a.ref, exist_ok=True)
    rows, bad, total = [], 0, 0.0
    for model in a.models.split(","):
        base = json.load(open(f"{HERE}/workflows/{model}.json"))
        base = base.get("prompt", base)
        for name in SETS[model]:
            wf = json.loads(json.dumps(base))
            for n in wf.values():
                i = n["inputs"]
                for k in ("text", "prompt"):
                    if isinstance(i.get(k), str) and i[k].strip() and "negative" not in n.get("_meta", {}).get("title", "").lower():
                        i[k] = PROMPTS[name]
                if "seed" in i and not isinstance(i["seed"], list):
                    i["seed"] = 1000
                if "filename_prefix" in i:
                    i["filename_prefix"] = "ab/quality"
                if not a.full:
                    if isinstance(i.get("width"), int) and "height" in i:
                        i["width"] = i["height"] = 768
                    if model == "qwen-image" and isinstance(i.get("steps"), int):
                        i["steps"] = 8
            ref = f"{a.ref}/{model}-{name}{'-full' if a.full else ''}.png"
            label = f"{model:10} {name:7}"
            try:
                img, sec = make(a.url, wf)
            except Exception as e:
                print(f"{label} FAILED: {e}", flush=True); bad += 1; continue
            total += sec
            note = "  (from the cache: tests nothing)" if sec < 2 else ""
            if a.save:
                img.save(ref); print(f"{label} {sec:6.1f} s  saved{note}", flush=True); continue
            if not os.path.exists(ref):
                print(f"{label} {sec:6.1f} s  no reference", flush=True); bad += 1; continue
            x, y = np.asarray(Image.open(ref).convert("RGB")).astype(int), np.asarray(img).astype(int)
            if x.shape != y.shape:
                print(f"{label} {sec:6.1f} s  DIFFERENT SIZE", flush=True); bad += 1; continue
            d = np.abs(x - y); mse = float((d ** 2).mean())
            if mse == 0:
                verdict = "identical"
            else:
                verdict = f"DIFFERENT: PSNR {10 * math.log10(255 ** 2 / mse):.1f} dB, largest difference {d.max()}, {100 * (d.max(-1) > 0).mean():.1f} % of the pixels"
            bad += mse != 0 or sec < 2
            print(f"{label} {sec:6.1f} s  {verdict}{note}", flush=True)
            rows.append(np.concatenate([x, y, np.clip(d * 8, 0, 255)], 1)[::2, ::2].astype(np.uint8))
    print(f"{total:.0f} s of generating; " + ("references saved" if a.save and not bad else f"{bad} problem(s)" if bad else "PASS: every image identical"))
    if a.sheet and rows:
        w = max(r.shape[1] for r in rows)
        Image.fromarray(np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])).save(a.sheet)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
