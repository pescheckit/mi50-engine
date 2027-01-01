# Ruby on the MI50

[Ruby](https://github.com/G0ldd1/ruby-gfx906) (MIT) is an inference engine written for this card (gfx906). We run it with
our own patches; it is the fastest of the three engines here. Its API is OpenAI-compatible and returns the same `timings`
as llama-server.

## Speed on one card

One chat on one MI50, Qwen4-35B-A3B:

| | First run (17 Dec) | Now (1 Jan) | Improvement |
|---|--:|--:|--:|
| Chat | 98.7 tok/s | **231 tok/s** | **2.3x as fast** |
| Code | 130 tok/s | **298 tok/s** | **2.3x as fast** |
| File edit | 162 tok/s | **353 tok/s** | **2.2x as fast** |
| Reading a long prompt (26K tokens) | 1192 tok/s | **2534 tok/s** | **2.1x as fast** |
| New coding-agent chat (20K tokens), first word | 17.0 s | **8.1 s** | **2.1x as fast** |
| Reading a new picture (1600x1200) | 27.8 s | **2.2 s** | **13x as fast** |

"First run" is Ruby 2.1.2 as released, with a Q4_K_M model file at 150 W. "Now" is Ruby 2.2.5 with our patches and the
UD-Q4_K_XL file at 190 W. The extra power itself gave 2-5 % on replies and 7 % on prompts.

## Ruby versions

Every version we ran, one card, tok/s:

| Version | Date (2026) | Power | Chat | Code | File edit | Long prompt (tokens read) |
|---|---|--:|--:|--:|--:|--:|
| 2.1.2 as released, Q4_K_M file | 17 Dec | 150 W | 98.7 | 130 | 162 | 1192 (26K) |
| 2.1.2 with our settings, UD-Q4_K_XL file | 17 Dec | 150 W | 163.9 | 213 | 282 | 1478 (26K) |
| 2.1.3 with our patch 03 | 18 Dec | 150 W | 164.0 | 214 | 286 | 1598 (26K) |
| 2.1.3, same build | 18 Dec | 190 W | 167.8 | 220 | 299 | 1712 (26K) |
| 2.2.2 with its fast kernels | 24 Dec | 190 W | 192.3 | 258 | 342 | 1847 (42K) |
| 2.2.2 with patches up to 06 | 25 Dec | 190 W | 226.6 | 295 | 368 | 2053 (65K) |
| 2.2.2 with patches up to 31 | 27 Dec | 190 W | 225 | 292 | 363 | 2474 (32K) |
| 2.2.4 with patches 08, 12, 19, 31, 40 | 31 Dec | 190 W | 222 | 289 | 367 (one run; 342-350 on 1 Jan) | 2534 (26K) |
| 2.2.4 with patches 41, 42 and 43 as well | 1 Jan | 190 W | 231 | 298 | 353 | 2509 (26K) |
| **2.2.5 with the same eight patches** | 1 Jan | 190 W | **231** | **299** | **354** | **2520 (26K)** |

2.2.4 and 2.2.5 with our patches were run in turn on one card on 1 January: all 11 replies identical, writing within 1 %, prompts within the
spread of two runs (2309 and 2520 tok/s at 26K, 25.0 and 26.2 s for one of 59K).

2.2.2 and 2.2.4 were run back to back on one card on 31 December, one round: every reply identical, chat -1.6 %, code
+2.7 %, file edits +5.7 %, prompts the same. Differences of 1-3 % are about the usual noise.

## The whole history

Every improvement we kept, from the first run until now. "Replies" is writing, "prompts" is reading.

| Date (2026) | What we did | Helps | Before | After | Gain |
|---|---|---|--:|--:|--:|
| 17 Dec | **First run: Ruby 2.1.2 as released** | | | 98.7 tok/s chat | |
| 17 Dec | Qwen's newer draft model (MTP head of 7 December) | replies | | | better drafts |
| 17 Dec | Remember the system prompt | new agent chat, first word | 17 s | 0.4 s | **-98 %** |
| 17 Dec | Prompt pieces of 2048 tokens | prompts, 26K | 1192 tok/s | 1283 tok/s | +8 % |
| 17 Dec | Model file with Q8 dense weights | chat | 100.8 tok/s | 116.5 tok/s | +16 % |
| | | prompts, 26K | 1283 tok/s | 1390 tok/s | +8 % |
| 17 Dec | UD-Q4_K_XL model file with its kernel table | chat | 116.5 tok/s | 163.9 tok/s | **+41 %** |
| | | prompts, 26K | 1392 tok/s | 1478 tok/s | +6 % |
| 18 Dec | Ruby 2.1.3 | prompts, 26K | 1481 tok/s | 1598 tok/s | +8 % |
| 18 Dec | Better lookups for file edits (patch 03) | file edit | 281.7 tok/s | 285.5 tok/s | +1 % |
| 18 Dec | 190 W instead of 150 W | chat | 163.8 tok/s | 167.8 tok/s | +2 % |
| | | prompts, 26K | 1598 tok/s | 1712 tok/s | +7 % |
| 18 Dec | Expert routing on the card | prompts, 26K | 1710 tok/s | 1721 tok/s | +0.7 % |
| 24 Dec | Ruby 2.2.2 with its fast kernels | chat | 167.8 tok/s | 192.3 tok/s | **+15 %** |
| | | prompts, 42K | 1694 tok/s | 1847 tok/s | +9 % |
| 25 Dec | Three upstream pull requests (patch 04) | chat | 192 tok/s | 212.7 tok/s | **+11 %** |
| 25 Dec | Matrix kernel walks memory in a better order | prompts, 8K | 2121 tok/s | 2295 tok/s | +8 % |
| 25 Dec | GDN scan in fewer instructions (05) | prompts | | | +1.7 % |
| 25 Dec | Launch arguments in the card's memory (06) | chat | 213.2 tok/s | 226.6 tok/s | +6 % |
| 26 Dec | Faster attention selection (07) | replies in a 50-65K chat | 230.2 tok/s | 235.3 tok/s | +2 % |
| 26 Dec | Attention index for long chats (08) | 2K new tokens in a 98K chat | 1.064 s | 0.992 s | -7 % |
| 26 Dec | No copy of a replaced answer (09) | next message in a 90K chat | 1.32 s | 1.00 s | -24 % |
| 26 Dec | Less preparation per message (10) | work before the first word, 98K | 264-290 ms | 82 ms | **-70 %** |
| 26 Dec | Draft model reads only what it needs (11) | next message in a 64K chat | 1802 tok/s | 1864 tok/s | +3 % |
| 26 Dec | Returning chats prepared ahead (12) | first switch to a 64K chat | 208 ms | 67 ms | **-68 %** |
| 26 Dec | Attention in smaller blocks (13) | replies in a 79K chat | 218 tok/s | 220 tok/s | +1 % |
| 26 Dec | GDN weights read once (14) | next message in a 64K chat | 1864 tok/s | 1884 tok/s | +1 % |
| 26 Dec | Only new text is split into tokens (15) | work before a 64-98K message | 82 ms | 30 ms | **-63 %** |
| 26 Dec | Chat template rendered twice, not three times (16) | same | 30 ms | 25 ms | -17 % |
| 26 Dec | Mixers write the next input directly (17) | prompts, 2-23K | 2127 tok/s | 2169 tok/s | +2 % |
| 26 Dec | Attention index laid out better (18) | new tokens in a 98K chat | | | +2.4 % |
| 26 Dec | Word table locked in the background (19) | first prompt after a start | 10837 ms | 10741 ms | -1 % |
| 26 Dec | Matrix kernel scheduled by hand (20) | prompts, 1-32K | | | +1.6-2.7 % |
| 26 Dec | Expert kernels share their input (21) | prompts, 4-32K | | | +2.3 % |
| 26 Dec | Prompt attention in assembly (22) | prompts, 4-32K | | | +1.5 % |
| 26 Dec | Faster expert routing (23) | prompts | | | +0.8 % |
| 26 Dec | Mixers load first (25) | prompts | | | +0.5-0.9 % |
| 27 Dec | GDN scan in assembly (27) | prompts | | | +2.7-3.2 % |
| 27 Dec | **Our own matrix kernel for prompts** (28) | prompts | | | **+4.2-4.7 %** |
| 27 Dec | Two expert steps in one (31) | prompts | | | +0.4-0.9 % |
| 30 Dec | Ruby 2.2.4: most of our patches are now in Ruby itself | | | | see the versions above |
| 31 Dec | Chats shared by all cards (40) | a 60K chat that moves to another card | 27.5 s | 0.25 s | **-99 %** |
| 1 Jan | Pictures read on the card instead of the processor (41) | a new 1600x1200 picture | 27.8 s | 2.2 s | **-92 %** |
| 1 Jan | Attention and mixer launches divided better, next weights preloaded (42, 43) | chat | 221 tok/s | 231 tok/s | +4 % |

From 18 December on, every change kept the replies the same, word for word. The one exception is patch 41: replies about a
picture can be worded differently, because the picture is now read more precisely (text chats are unchanged).

## More detail

| Page | What is in it |
|---|---|
| [Every change](docs/changes.md) | each patch and setting, its effect and how to turn it off |
| [Measurements](docs/measured.md) | all test tables, including what did not help |
| [Upstream's gates](docs/upstream-gates.md) | the checks a patch must pass before we send it to Ruby |
| [Three engines compared](../RESULTS.md) | Ruby, llama.cpp and vLLM side by side |

## Use

From the repository's top folder:

```bash
ruby/build.sh dev                                          # mi50/ruby:dev (first build ~12 minutes)
bench/chat/ab.sh --card 7 "prod=-" "x=mi50/ruby:dev G9_X=1"      # A/B against what gpu-7 serves
docker run -d --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e ROCR_VISIBLE_DEVICES=0 -v /srv/models/qwen4-35b-a3b:/models:ro -p 8080:8080 \
  -e MODEL=Qwen4-35B-A3B-UD-Q4_K_XL.gguf -e CTX=131072 -e G9_SYS_CHECKPOINT=1 -e G9_PCHUNK=2048 \
  -e G9_CHAT_RESUME_MB=8192 -e G9_MTP_JOINT=0 -e G9_MOE_DEV=1 -e ARGS="--mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" \
  mi50/ruby:2.1.3-p3                                       # serve one card
```

A new patch goes in `patches/` (a `git diff` against the Ruby release), built under a new tag.
