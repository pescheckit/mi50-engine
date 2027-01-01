# Mistral 5 Nano on two cards

Mistral 5 Nano (NemoChonk Nano 95B-A7B, 4-bit experts, 8-bit rest) on two MI50 32 GB, meant
as the model that plans and hands work to two Qwen4 on [Ruby](../ruby/).

The engine is [mi50-lab/mistral-5-nano-mi50](https://github.com/mi50-lab/mistral-5-nano-mi50) at the commit in
[sources.env](../sources.env), with our own change in `patches/`: the engine's RAM is pinned.

| Two cards | Writing | Reading | Measured |
|---|--:|--:|---|
| llama.cpp + [PR 35165](https://github.com/ggml-org/llama.cpp/pull/35165), `-sm tensor` | 58 tok/s | 1118 tok/s | by us, 190 W, 2026-12-31 (UD-Q4_K_XL file) |
| llama.cpp, `-sm layer` | 49 tok/s | 899 tok/s | by us, same session |
| **this engine, 30 everyday questions** | **203 tok/s** | | by us, 190 W, 2026-12-31, reading included (`tools/everyday.py`) |
| this engine, three code edits | 235 tok/s | about 2,100 tok/s | by us, same day, prompts of 1,200 to 1,600 tokens |
| this engine | 211 tok/s | 2,411 tok/s | by mi50-lab, 150 W: the same 30 questions, and a text of 6,099 tokens |

We got the same number of tokens as mi50-lab on the 30 questions (47,473). 190 W was not faster than their 150 W.

**Pinned RAM** (`patches/01-pinned-ram.patch`, `PINNED_RAM=0` turns it off). Without it Linux can move or swap the engine's RAM, and
the driver stops the cards each time. Same cards, one run each, 2027-01-01, same words:

| | before | pinned |
|---|--:|--:|
| A short question right after a text of 60,000 tokens | 1.31 and 1.03 s | 0.54 and 0.67 s |
| Reading that text | 2,074 and 2,262 tok/s | 2,321 and 2,319 tok/s |

Measured with the kernel arguments on the card as well, which made no difference (below).

**Tried and left off:** kernel arguments in card memory (Ruby's `launch_vram.cpp` loaded in front of HIP), which gives Ruby 5-6 %:
here 189-234 tok/s before, 191-229 with it, 189-232 with the kernels' code loaded ahead too. We did not count how many launches it
caught. Also left off: copying repeated text (`QZ_TP2_NACHSCHLAG=7`, in the source but not in the project's docs). Edits
235 -> 241 tok/s, questions 203 -> 204, but one of three greedy edits came out with a different text.

## Without refusals

`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` differs from Mistral's release in 72 dense tensors; the 4-bit experts are the
same bytes. Replacing those 72 in the GGUF gives a file this engine loads as it is. GGUFs of it made by others use
another layout and were not tried.

## Run

The model is `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (59.9 GB) from ggml-org at the revision in the project's
guide; `models.sha256` there has its checksum. It has its own licence: read it before use.

- **Name the two cards** in `ROCR_VISIBLE_DEVICES=GPU-<id>,GPU-<id>` and pass only their render nodes. Without it the
  script takes any two cards with 30.5 GB free.
- Both cards have to be empty.
- `QZ_API_KEY_FILE` is required, because the server listens on the container's network.
- Don't install the services in the project's `host/` folder: its guard switches the machine off when a card is missing.
- `response_format` and JSON schemas are accepted but not enforced.
