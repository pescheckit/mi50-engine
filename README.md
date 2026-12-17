# mi50-engine

Fast Qwen4-35B-A3B on AMD Instinct MI50 32 GB (gfx906) cards: the engines, our patches and settings for each, a
model file that runs faster, and the benchmarks behind every choice. One full copy of the model per card, one chat
at a time on each.

| Folder | Engine | One chat on one MI50 at 150 W, all improvements on |
|---|---|---|
| [ruby/](ruby/) | [Ruby](https://github.com/G0ldd1/ruby-gfx906), written for gfx906 | **chat 116, code 157, file edit 215 tok/s; prompts 1370-1500 tok/s** |
| [llamacpp/](llamacpp/) | llama.cpp, [gfx906 fork](https://github.com/sixvolts/llamacpp-gfx906-furnace) | chat 68, code 87, file edit 97 tok/s; prompts 900-1040 tok/s |
| [vllm/](vllm/) | vLLM, [gfx906 wheels](https://github.com/ttdxq/gfx906-vllm) | chat 67, code 88, file edit 101 tok/s; prompts 630-760 tok/s |

The three side by side, and how they were measured: [RESULTS.md](RESULTS.md). Each engine's folder has its build,
the improvements that apply to it and its own measurements.

Shared by every engine:

- [model/](model/): `hybrid.py` builds the **Q8-dense** file: the MoE experts of a Q4_K_M GGUF byte for byte, with
  the dense weights (attention, GDN out, shared expert) copied raw from the Q8_0 GGUF of the same model. With Ruby:
  prompts +8 %, replies +15-28 %, 0.6 GB more VRAM.
- [bench/](bench/): benchmarks over the OpenAI API, for any engine:
  - `prefill.py`: prompt reading at 1.6K to 52K tokens, and a coding agent starting sessions with the same 20K-token
    system prompt and tools;
  - `seeds.py`: reply speed with fixed seeds, and a hash of every reply;
  - `bench.py`: chat, code and edit, and several chats at once;
  - `answers.py`: maths, Dutch, tool calls, images, a fact in a 59K prompt (must print ALL PASS);
  - `ab.sh`: A/B of Ruby settings or images on one card;
  - `compare.sh`: the three engines at once, one card each.

## Use

On the GPU machine, with Docker and the cards' `/dev/kfd` and `/dev/dri`. Set the paths in `bench/config.sh`
(model folder, model file, results folder), then:

```bash
python3 model/hybrid.py Qwen4-35B-A3B-Q4_K_M.gguf Qwen4-35B-A3B-Q8_0.gguf Qwen4-35B-A3B-Q4_K_M-Q8dense.gguf
ruby/build.sh 2.1.2-p1                                    # mi50/ruby:2.1.2-p1 (first build ~12 minutes)
bench/ab.sh "base|mi50/ruby:2.1.2-p1|" "chunk|mi50/ruby:2.1.2-p1|-e G9_PCHUNK=2048"   # A/B on CARD (default 7)
BENCH=prefill.py bench/ab.sh ...                          # prompt reading instead of seeds.py
bench/compare.sh                                          # Ruby, llama.cpp, vLLM on cards 5, 6, 7
```

`hybrid.py` needs `pip install gguf numpy`. If the cards already serve (a container per card), set `SERVING` (for
example `llama-{n}`) and the scripts stop that container for a test and start it again afterwards; with
`STATUS_URL` they first wait until nobody is using the card.

## Licence

MIT (`LICENSE`). Ruby and llama.cpp are MIT, vLLM is Apache 2.0; they are fetched at build time and keep their
own licences.
