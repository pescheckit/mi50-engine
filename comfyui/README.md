# ComfyUI on the MI50

Image generation on the same cards as the chat engines. AMD's PyTorch releases dropped gfx906, so this folder
builds on [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906), which publishes a daily ComfyUI image with
PyTorch 2.14.1 on a ROCm 10.1 that still carries gfx906 kernels. We pin that image by digest and add the
[GGUF loader](https://github.com/city96/ComfyUI-GGUF), so 20B image models such as Qwen-Image fit in 32 GB as Q8_0.

CI (`.github/workflows/build.yml`, job `comfyui`) builds the image on every change and every Monday, and starts
ComfyUI once on the CPU (`--quick-test-for-ci`), so a broken base image or loader shows up before a deploy does.

## Run

```bash
docker build -t mi50/comfyui comfyui/
docker run -d --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -e ROCR_VISIBLE_DEVICES=7 -e PERSISTENCE_PATH=/data -v $PWD/comfy-data:/data -p 8188:8188 mi50/comfyui
```

`--disable-dynamic-vram` is the default argument: ComfyUI 0.34+ needs it on gfx906 under ROCm 7.14 and newer.
Arguments passed to `docker run` replace the defaults, so keep that one.

## What to expect

The MI50 has no matrix cores: about 26 TFLOPS fp16 on paper, and image models are bound by compute, unlike
chat decoding, which is bound by memory. Estimates for Qwen-Image (20B) at 1024x1024, not measured yet:
~25-30 s a step with CFG (12-15 min for 30 steps), ~2 min with an 8-step Lightning LoRA without CFG.
Measured numbers go here once the image has run on a card.
