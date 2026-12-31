# mi50-engine

Fast chat, images and video on AMD Instinct MI50 32 GB (gfx906) cards: the engines, our patches and settings for
each, a model file that runs faster, and the benchmarks behind every choice. Every engine is published as an image
with all patches in it (see [Images](#images)).

Chat: Qwen4-35B-A3B, one full copy of the model per card, one chat at a time on each.

| Folder | Engine | One chat on one MI50, UD-Q4_K_XL file, all improvements on |
|---|---|---|
| [ruby/](ruby/) | [Ruby](https://github.com/G0ldd1/ruby-gfx906), written for gfx906 | **190 W: chat 225, code 292, file edit 363, programming 307 tok/s; prompts 2420-2730 tok/s** (2.2.2 with patches 02-31, 2026-12-27) |
| [llamacpp/](llamacpp/) | llama.cpp, [gfx906 fork](https://github.com/sixvolts/llamacpp-gfx906-furnace) | 190 W: chat 73, code 94, file edit 104, programming 96 tok/s; prompts 990-1150 tok/s (2026-12-18) |
| [vllm/](vllm/) | vLLM, [gfx906 wheels](https://github.com/ttdxq/gfx906-vllm) | 190 W: chat 76, code 97, file edit 108, programming 100 tok/s; prompts 960-980 tok/s (2026-12-18) |

Images and video: [comfyui/](comfyui/), ComfyUI 0.49 on PyTorch 2.15 + triton for gfx906 with the GPU-Tuning node,
sixteen patches and twenty small custom nodes of our own. All models in 16-bit (computed in fp16), warm (models loaded),
190 W per card unless noted:

| Model | What | Cards | Time |
|---|---|---|---|
| Z-Image Turbo | image 1024x1024, 8 steps | 4 | **13-15 s** (20 s on two, 29.5 s on one) |
| Qwen-Image 2.1 | image 1024x1024, 25 steps | 4 | **35 s** (60 s on two, 97 s on one) |
| LTX-2.5 22B | video from an image, 1024x768, 5 s at 24 fps with audio (`ltx-i2v-4cards.json`) | 4 | **1 min 26 s** (1 min 57 s on two, `ltx-i2v-fast.json`) |
| SeedVR2 7B | video upscale, 21 frames to 1536x1152, everything | 2 | **108 s** |
| SeedVR2 7B | sampling 41 frames at 1536x1152 | 2 | **23 s** (42 s on one) |

Images are pixel for pixel what one card and the stock kernels make ([quality.py](bench/comfyui/quality.py)). 225 W
instead of 190 W was 5-6 % faster before patch 13 ([power](comfyui/README.md#power)); what was tried and what it gave is in
[comfyui/README.md](comfyui/README.md#what-we-tried-and-what-happened).

At 190 W, each with its best settings, Ruby (2.1.3, 2026-12-18; 307 tok/s now) wrote 236 tok/s on the programming tasks (`bench/chat/code.py`), llama.cpp 96
and vLLM 100.

The three side by side, and how they were measured: [RESULTS.md](RESULTS.md). Each engine's folder has its build,
the improvements that apply to it and its own measurements.

Shared by every engine:

- [model/](model/): `udxl.sh` builds the **UD-Q4_K_XL** file we serve: Unsloth's UD-Q4_K_XL tensor recipe (read
  from the headers of `unsloth/Qwen4-35B-A3B-GGUF`) applied to the Q8_0 GGUF of any Qwen4-35B-A3B fine-tune, with
  Unsloth's importance matrix. With Ruby and its `Qwen4-35B-A3B-UD-Q4_K_XL.tune`: replies +31-41 % and prompts
  +6-9 % over the Q8-dense file.
  `hybrid.py` builds the earlier **Q8-dense** file: the MoE experts of a Q4_K_M GGUF byte for byte, with
  the dense weights (attention, GDN out, shared expert) copied raw from the Q8_0 GGUF of the same model. With Ruby:
  prompts +8 %, replies +15-28 %, 0.6 GB more VRAM.
- [bench/chat/](bench/chat/): chat benchmarks over the OpenAI API, for any engine:
  - `prefill.py`: prompt reading at 1.6K to 52K tokens, and a coding agent starting sessions with the same 20K-token
    system prompt and tools;
  - `seeds.py`: reply speed with fixed seeds, and a hash of every reply;
  - `bench.py`: chat, code and edit, and several chats at once;
  - `answers.py`: maths, Dutch, tool calls, images, a fact in a 59K prompt (must print ALL PASS);
  - `agent.py`: a long coding-agent conversation (50-88K tokens, tool calls, `--replay` sends replies back the way
    clients do) on Ruby's own source (`corpus.sh` fetches it), with reply hashes; `depth.py`: prompt reading of
    1-4K new tokens on a cached 32-98K real-text context;
  - `suite.py`: all of them into one JSON; `ab.py` (`ab.sh`): A/B of images or settings on a card that serves, with
    that container's exact setup, repeats in alternating order and one table with medians, spread and hashes;
    `ab-free.sh`: the same on a free card; `load.py`: two cards busy at once, and a router in front of them;
  - `compare.sh`: the three engines at once, one card each.
  - `upstream-gate.sh`: upstream Ruby's CONTRIBUTING.md gates (KLD against llama.cpp, `--check-n`, MTP lossless, cold
    prompt, `bench.sh` + pp8192) for one Ruby build on one card; see [ruby/README.md](ruby/README.md#upstreams-gates-benchchatupstream-gatesh).
- [bench/comfyui/](bench/comfyui/): image and video benchmarks for ComfyUI: `run.py` runs a workflow and times it, with the
  cards' power and clock; `ab.sh` runs each arm in its own test container on its own card(s), all at once;
  `compare.py` says whether two outputs (images, videos, latents) are identical; `workflows/` has Z-Image,
  Qwen-Image, LTX-2.5 image-to-video and a small SeedVR2 upscale.
  `quality.py` makes ten fixed images (text, hands, a face, dark gradients, fine patterns) with Z-Image and Qwen-Image
  and compares them pixel by pixel with references from the version you trust, in 3-4 minutes.

- [sources.env](sources.env) and [src.sh](src.sh): each engine's upstream commit; `./src.sh ruby` clones it into
  `ruby/src` with our patches applied (also `llamacpp`, `vllm`, `all`).

## Images

CI builds every engine from the pinned sources on each push to main and publishes it:

```bash
docker pull ghcr.io/pescheckit/mi50-ruby:latest       # Ruby plus our patches (portable CPU code)
docker pull ghcr.io/pescheckit/mi50-llamacpp:latest   # the gfx906 llama.cpp fork
docker pull ghcr.io/pescheckit/mi50-vllm:latest       # vLLM from ttdxq's gfx906 wheels
docker pull ghcr.io/pescheckit/mi50-comfyui:latest    # ComfyUI with GPU-Tuning and our patches, for images and video
```

Besides `latest`, every build is tagged with the upstream version and our commit (`mi50-ruby:2.2.4-<commit>`,
`mi50-comfyui:v0.49.0-19933c7`): pin one of those to run a known build. The images carry every patch in this repository,
so nothing needs to be built locally; [comfyui/README.md](comfyui/README.md) shows how to run ComfyUI.

## Use

On the GPU machine, with Docker and the cards' `/dev/kfd` and `/dev/dri`. Set the paths in `bench/chat/config.sh`
(model folder, model file, results folder), then:

```bash
model/udxl.sh /models Qwen4-35B-A3B-Q8_0.gguf imatrix_unsloth.gguf Qwen4-35B-A3B-UD-Q4_K_XL.gguf   # ~6 min, CPU
python3 model/hybrid.py Qwen4-35B-A3B-Q4_K_M.gguf Qwen4-35B-A3B-Q8_0.gguf Qwen4-35B-A3B-Q4_K_M-Q8dense.gguf
ruby/build.sh 2.1.3-p3                                    # mi50/ruby:2.1.3-p3 (first build ~12 minutes)
bench/chat/ab.sh --card 7 --repeats 2 "prod=-" "chunk=mi50/ruby:2.1.3-p3 G9_PCHUNK=2048"   # A/B against what gpu-7 serves
bench/chat/ab-free.sh "base|mi50/ruby:2.1.3-p3|" "chunk|mi50/ruby:2.1.3-p3|-e G9_PCHUNK=2048"   # on a free card
BENCH=prefill.py bench/chat/ab-free.sh ...                     # prompt reading instead of seeds.py
bench/chat/compare.sh                                          # Ruby, llama.cpp, vLLM on cards 5, 6, 7
```

`hybrid.py` needs `pip install gguf numpy`. If the cards already serve (a container per card), set `SERVING` (for
example `gpu-{n}`) and the scripts stop that container for a test and start it again afterwards; with
`STATUS_URL` they first wait until nobody is using the card.

## Licence

MIT (`LICENSE`). Ruby and llama.cpp are MIT, vLLM is Apache 2.0; they are fetched at build time and keep their
own licences.
