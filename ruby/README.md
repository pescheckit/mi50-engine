# Ruby: the fastest of the three here

[Ruby](https://github.com/G0ldd1/ruby-gfx906) (MIT), an inference engine written for gfx906, at a release (`REF` in
`build.sh`, default v2.1.3), plus the patches in `patches/`. Ruby has its own GPU kernels for this card (decode matvecs, MoE experts,
Gated DeltaNet, QSA attention), MTP drafting that checks drafts in fewer passes over the weights, and drafts copied
from the chat for file edits. Its API is OpenAI-compatible and returns the same `timings` llama-server does, so
tools written for llama-server work with it.

## Our improvements

| | Setting | Effect on one card |
|---|---|---|
| Qwen's MTP head of 2026-12-07 | `--mtp-file` with `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` | better drafts (the head file sets depth 4, gap 4) |
| Kernel table | `G9_TUNE` in `Dockerfile` | Ruby's tuned choices for Q4_K_M (it picks them by file name) |
| System-prompt checkpoint | `G9_SYS_CHECKPOINT=1` | new coding-agent session: first token 17 s -> 0.4 s |
| Prompt chunk 2048 | `G9_PCHUNK=2048` | prompts +7 % |
| Q8-dense model file (replaced) | `../model/hybrid.py` | prompts +8 %, replies +15-28 % |
| **UD-Q4_K_XL model file** | `../model/udxl.sh` + `G9_TUNE` | on top of Q8-dense: prompts +6-9 %, replies +31-41 % |
| Conversations kept in RAM | `G9_CHAT_RESUME_MB=8192` (with `--ulimit memlock=-1`) | a chat that comes back to a card is not read again |
| **Ruby 2.1.3** | `REF` in `build.sh` | prompts +6-8 % (6.5K-52K tokens), new agent session 13.8 -> 12.8 s |
| **Edit lookups** from the gfx900 fork (its 5208b68) | `patches/03-...`, on | edits +1-2 %; follows a copy past its breaks and reads `grep -n` and diff output |
| Draft depth by chain probability, gfx900 fork (its 1f45ea1) | `patches/02-...`, off (`G9_MTP_JOINT=0`) | 3-6 % slower on the MI50 |
| Drafting with the sampler's draw (until 2.1.2-p1) | dropped | no net gain, see below |

### Ruby 2.1.3 with patches 02 and 03 (2026-12-18)

One MI50 at 150 W, UD-Q4_K_XL file, `bench/suite.py` (`prefill.py`, `seeds.py` and `code.py`, six programming tasks as a
coding agent sends them). Every arm wrote the same text (same hashes), so only speed differs. Two rounds:

| tok/s | 2.1.2-p1 | 2.1.3 | 2.1.3 + 02 | **2.1.3 + 03, 02 off** |
|---|--:|--:|--:|--:|
| prompt 6.5K / 26K / 52K | 1549 / 1481 / 1446 | | | **1648 / 1598 / 1565** |
| new agent session, 20K tokens | 13.8 s | | | **12.8 s** |
| chat / code / edit | 163.5 / 212.7 / 281.7 | 163.9 / 213.1 / 281.7 | 154.6 / 205.7 / 268.3 | **164.0 / 213.5 / 285.5** |
| programming, all six / tool-call edit | 230.0 / 305.6 | 230.7 / 305.5 | 225.8 / 308.1 | 229.1 / **312.1** |

The 2.1.3 column is patch 03 with its switches off (`G9_LOOKUP_ANCHOR=0 G9_LOOKUP_SUBST=0 G9_LOOKUP_TIE=0
G9_LOOKUP_STRIP=1`), which drafts as 2.1.3 does. The MTP head's own settings stay best: a draft vocabulary of 32K or 98K
and patch 02's thresholds (`G9_MTP_PMIN` 0.4 / 0.6) gave 220-230 against 229-231 for programming.

## Measured

One MI50 at 150 W, a Q4_K_M GGUF of Qwen4-35B-A3B (an uncensored fine-tune, same architecture and size), sampling
at temperature 1.0, top_p 0.95, top_k 20, one chat, 2026-12-16/17. `../bench/bench.py`, same card and session for every row:

| tok/s | llama.cpp (gfx906 fork) | llama.cpp, new MTP head and `-bs` | **Ruby** |
|---|--:|--:|--:|
| chat | 62 | 68 | **93** (+50 %) |
| code | 77 | 83 | **117** (+52 %) |
| file edit | 93 | 99 | **169** (+82 %) |
| prompt of 5K tokens | 961 | 952 | **1200** (+25 %) |

Ruby with 8 chats on one card (`SLOTS=8`): 117 tok/s in total at 2, 156 at 4, 179 at 8. Slower per chat than
a card each, so with eight cards we run one chat per card.

`../bench/answers.py` passes on Ruby: maths, Dutch, effort off, a tool call and its result, a streamed tool call,
an image, and a needle in a 59K-token prompt.

## Prompt reading and the model file (2026-12-17)

`../bench/prefill.py` on one card: fresh prompts of several lengths, and a coding agent starting three new conversations
with the same 20K-token system prompt and tools. Each change on top of the row above it; base ran twice, 1-2 % apart.

| | 1.6K | 6.5K | 26K | 52K tokens | new agent chat, first token |
|---|--:|--:|--:|--:|--:|
| Ruby 2.1.2 with the head and table above | 1278 | 1218 | 1192 | 1176 | 17.0 s |
| + `G9_SYS_CHECKPOINT=1` | 1258 | 1218 | 1192 | 1176 | **0.4 s** (first one 17 s) |
| + `G9_PCHUNK=2048` | 1352 | 1304 | 1283 | 1257 | 0.4 s |
| + Q8-dense model file | **1464** | **1420** | **1390** | **1363** | 0.4 s |
| (`G9_PCHUNK=4096` instead) | 1363 | 1307 | 1293 | 1278 | 0.4 s |

**Q8-dense file** (`../model/hybrid.py`): our Q4_K_M file with its dense weights (attention, GDN out, shared expert;
220 tensors) copied raw from the Q8_0 file of the same repo; the experts are byte-identical. Ruby's prefill GEMMs
read Q8_0 directly and convert other types to int8 again for every chunk, and its decode matvecs are faster on
Q8_0 too. +0.6 GB VRAM, more precise dense weights. Replies with `../bench/seeds.py`, same settings otherwise:

| tok/s | chat | Dutch | code | edit | thinking |
|---|--:|--:|--:|--:|--:|
| Q4_K_M file | 100.8 | 88.9 | 131.4 | 167.4 | 94.5 |
| **Q8-dense file** | **116.5** | **105.9** | **157.0** | **214.4** | **109.0** |

`../bench/answers.py`: all pass on the Q8-dense file.

**UD-Q4_K_XL file** (`../model/udxl.sh`, served since 2026-12-17): Unsloth's UD-Q4_K_XL recipe, read from the tensor
types in their GGUF headers (gate/up experts Q4_K in layers 0-23 and Q5_K above, down experts Q5_K/Q6_K, dense
weights Q8_0, embeddings IQ4_NL), applied to the uncensored Q8_0 file with Unsloth's importance matrix, plus Ruby's
`Qwen4-35B-A3B-UD-Q4_K_XL.tune`. 35.6 GB. Same seeds, two rotated rounds each, identical results in both:

| tok/s | chat | Dutch | code | edit | thinking | prompt 1.6K | 6.5K | 26K |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Q8-dense file | 116.5 | 106.0 | 157.0 | 214.5 | 109.0 | 1483 | 1423 | 1392 |
| **UD-Q4_K_XL file** | **163.9** | **150.9** | **213.2** | **281.7** | **149.3** | **1623** | **1548** | **1478** |

Tried in the same session, not deployed: `G9_LOOKUP_RUN=0` (Ruby issue #24: same speed here), `G9_EDIT_CHECKPOINT=1`
(about 2 % slower replies).

## What we tried on top (bench/seeds.py, fixed seeds: identical text in every arm)

| tok/s | chat | Dutch | code | edit | thinking |
|---|--:|--:|--:|--:|--:|
| Ruby 2.1.2 as released | 98.7 | 87.1 | 130.1 | 162.4 | 93.4 |
| + kernel table for our file (`G9_TUNE`) | 101.0 | 88.8 | 131.5 | 162.2 | 94.5 |
| + drafts from the sampler's draw, margin 1 | 90.3 | 79.5 | 124.2 | 171.5 | 85.7 |
| + drafts from the sampler's draw, Ruby's depth | 98.1 | 87.7 | 128.6 | 164.2 | 92.6 |
| `G9_MTP_GAP=2` / `6` | 98.9 / 100.2 | 84.2 / 90.2 | 130.8 / 128.4 | 169.3 / 169.3 | 91.7 / 94.3 |
| `G9_PLE_PF=0` | 98.1 | 88.0 | 128.8 | 164.2 | 92.7 |

Run-to-run noise is about 2-3 %, so only the drafting row with margin 1 is a real change, and it trades chat for
edits. Ruby as released is already at its best for one chat on our card.

- **Kernel table.** Ruby picks its tuned kernel choices by file name, and our file's name does not match
  Unsloth's. The image points `G9_TUNE` at the table for the same quant. Within noise, kept because it is
  what Ruby measured best.
- **Drafting with the sampler's draw** (`patches/01-draft-with-the-samplers-draw.patch`). At temperature 1 the
  reply is a random draw from the model's top tokens, and Ruby's MTP head drafts its top-1, so a draft only
  survives when the draw lands on it. Ruby's draw is a counter draw (seed and position), so the draft can make
  the very same draw on the head's distribution. Drafts are then kept more often (0.78 -> 0.93 a cycle on chat),
  and the text stays byte-identical, as the verify is unchanged. But each cycle costs more (19 -> 23 ms: a top-20
  on every draft, and the margin rule drafts deeper), which eats the gain, and with Ruby's own depth rule it is
  even. Dropped with 2.1.3 (it was off, `G9_DRAFT_SEED=0`); the patch is in this repo's history.

## Use

From the repository's top folder:

```bash
ruby/build.sh dev                                          # mi50/ruby:dev (first build ~12 minutes)
bench/ab.sh "name|mi50/ruby:dev|-e G9_X=1" ...             # A/B on CARD (default 7)
docker run -d --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e ROCR_VISIBLE_DEVICES=0 -v /srv/models/qwen4-35b-a3b:/models:ro -p 8080:8080 \
  -e MODEL=Qwen4-35B-A3B-Q4_K_M-Q8dense.gguf -e CTX=131072 -e G9_SYS_CHECKPOINT=1 -e G9_PCHUNK=2048 \
  -e G9_CHAT_RESUME_MB=8192 -e G9_MTP_JOINT=0 -e ARGS="--mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" \
  mi50/ruby:2.1.3-p3                                       # serve one card
```

A new patch goes in `patches/` (a `git diff` against the Ruby release), built under a new tag.
