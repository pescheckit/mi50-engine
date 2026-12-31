# Upstream's gates: `bench/chat/upstream-gate.sh`

A patch we send to upstream Ruby ([G0ldd1/ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906)) has to pass the gates in
its CONTRIBUTING.md, run its own way. This script runs all of them for one Ruby build on one card, on upstream's model
(unsloth's Qwen4-35B-A3B UD-Q4_K_XL), and ends with a single summary block:

```bash
bench/chat/upstream-gate.sh RUBY_BIN LLAMA_BIN Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf wiki.test.raw REF_DIR CARD [OUT_DIR]
```

- `RUBY_BIN`: the build/bin of a Ruby tree built with upstream's `scripts/build.sh g9-kld g9-gen`.
- `LLAMA_BIN`: upstream llama.cpp built for ROCm and gfx906. Upstream measures against `15dd330`.
- The binaries run in Docker, in `IMG`, upstream's pinned ROCm 7.14 base by default.
- `CARD` is the ROCR index, and the script uses that card only. Runs on different cards can go at the same time.
- Set `SKIP="bench pp8192"` for a quality-only pass of about 10 minutes. The full run takes about 35 minutes.

What it checks:

| Gate | Upstream's rule | How it's run |
|---|---|---|
| KLD | decode-path KLD against llama.cpp on the same GGUF; for Qwen4 relative to llama.cpp's own noise | `g9-kld --chunks 64` one token at a time, then with `--prefill`, against llama.cpp's one-token reference |
| Token identity | `g9-gen --check-n`: 0 columns differ | `--check-n --mtp 1` on a short prompt and on tests/longprompt.txt (about 5.5K tokens) |
| MTP is lossless | greedy text identical with and without MTP | md5 of 128 greedy tokens at `--mtp 0`, `1` and `2` |
| Cold prompt | a fresh process with a prompt over one prefill chunk (1024 tokens) gives the same text at `--mtp 1` and `--mtp 0` | tests/longprompt.txt, one process for each depth |
| Speed | idle GPU, rest before each run, same-day llama.cpp on the same file and cap; decode, pp512, pp8192 | upstream's `models/qwen4-35b-a3b/bench.sh` (COOL=40), plus pp8192 for both. Every run prints the power cap and junction |

**Qwen4's KLD gate is relative.** llama.cpp with its default batch already differs from its own one-token reference by
more than the fixed 0.01 limit upstream uses for other models. So a build passes when its mean KLD is at most
llama.cpp's mean KLD + 2 standard errors, and its same-top rate is within 1.5 points of llama.cpp's. g9-kld also prints
a `GATE PASS/FAIL` line; it uses the old fixed limit, so ignore it for Qwen4.

**The reference is made once.** On the first run with an empty `REF_DIR`, the script runs llama.cpp's
`llama-perplexity -c 512 --chunks 64 -b 512 -ub 1 --kl-divergence-base`, which is upstream's `models/kld.sh` line with 64
chunks. That takes about 12 minutes and writes an 8 GB `.kldbase`. A default-batch run against it follows (about 1
minute) and stores the noise floor in `REF_DIR/noise.txt`. Every later run compares with the same two files, so keep
them. Delete them when the model file or the text changes.

**The text is wikitext-2, not upstream's.** Upstream's Qwen4 numbers use a text it calls "longtext", which is not
published. We use the wikitext-2-raw test file
([zip](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip), the one llama.cpp's
`scripts/get-wikitext-2.sh` fetches). The KLD on it is higher than upstream's 0.0176, so don't compare absolute
numbers. The relative gate holds on either text. A PR should say which text it used. On one MI50 at 190 W, upstream
main f1cfe90 against llama.cpp 15dd330:

| 64 × 512 tokens of wiki.test.raw | Mean KLD | Same top |
|---|--:|--:|
| llama.cpp, default batch (the noise floor) | 0.024323 ± 0.000569 | 93.658 % |
| Ruby decode | 0.024118 ± 0.000565 | 94.032 % |
| Ruby prefill | 0.024783 ± 0.000582 | 93.578 % |

**`g9-gen --pp 8192` needs `--ctx`.** On Qwen models, upstream's g9-gen keeps its default 4096 context for `--pp N` and
stops with `qwen4: context full` past that. The Glimmer path raises the context by itself. The script passes
`--ctx 9216`; pass it too when you run pp8192 by hand. For the same reason the long-prompt checks pass `--ctx 8192`.
