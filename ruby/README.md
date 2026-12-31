# Ruby on the MI50

[Ruby](https://github.com/G0ldd1/ruby-gfx906) (MIT) is an inference engine written for this card (gfx906). We run it with
our own patches; it is the fastest of the three engines here. Its API is OpenAI-compatible and returns the same `timings`
as llama-server.

## Speed on one card

One chat on one MI50, Qwen4-35B-A3B:

| | First run (17 Dec) | Now (27 Dec) | Improvement |
|---|--:|--:|--:|
| Chat | 98.7 tok/s | **225 tok/s** | **2.3x as fast** |
| Code | 130 tok/s | **292 tok/s** | **2.2x as fast** |
| File edit | 162 tok/s | **363 tok/s** | **2.2x as fast** |
| Reading a long prompt (26K, now 32K tokens) | 1192 tok/s | **2474 tok/s** | **2.1x as fast** |
| New coding-agent chat (20K tokens), first word | 17.0 s | **8.1 s** | **2.1x as fast** |

"First run" is Ruby 2.1.2 as released, with a Q4_K_M model file at 150 W. "Now" is Ruby 2.2.2 with our patches and the
UD-Q4_K_XL file at 190 W. The extra power itself gave 2-5 % on replies and 7 % on prompts. Ruby 2.2.4, which the image
has since 30 December, has not been timed yet.

## How replies got faster

| Date (2026) | What we did | Chat | Code | File edit | Gain on chat |
|---|---|--:|--:|--:|--:|
| 17 Dec | Ruby 2.1.2 as released | 98.7 | 130.1 | 162.4 | |
| 17 Dec | Our model file with Q8 dense weights | 116.5 | 157.0 | 214.4 | +18 % |
| 17 Dec | UD-Q4_K_XL model file with its kernel table | 163.9 | 213.2 | 281.7 | **+41 %** |
| 18 Dec | Ruby 2.1.3 with our edit-lookup patch | 164.0 | 213.5 | 285.5 | |
| 18 Dec | 190 W instead of 150 W | 167.8 | 220.0 | 298.9 | +2 % |
| 24 Dec | Ruby 2.2.2 with its fast kernels switched on | 192.3 | 258.3 | 342.0 | **+15 %** |
| 25 Dec | Three upstream pull requests ported (patch 04) | 212.7 | 277.8 | 349.1 | **+11 %** |
| 25 Dec | Launch arguments in the card's memory (patch 06) | 226.6 | 294.9 | 367.7 | +6 % |
| 27 Dec | Now, with every patch up to 31 | **225** | **292** | **363** | |

All in tok/s. The patches of 26 and 27 December were for prompts and long chats; the last row was measured with another test
(`ab.py`), so the small drop in it is not a slowdown we know of.

## How prompts got faster

| Date (2026) | What we did | Measured on | Before | After | Gain |
|---|---|---|--:|--:|--:|
| 17 Dec | Prompt pieces of 2048 tokens | 26K tokens | 1192 | 1283 | +8 % |
| 17 Dec | Our model file with Q8 dense weights | 26K tokens | 1283 | 1390 | +8 % |
| 17 Dec | UD-Q4_K_XL model file | 26K tokens | 1392 | 1478 | +6 % |
| 18 Dec | Ruby 2.1.3 with our patch | 26K tokens | 1481 | 1598 | +8 % |
| 18 Dec | 190 W instead of 150 W | 26K tokens | 1598 | 1712 | +7 % |
| 24 Dec | Ruby 2.2.2 with its fast kernels | 42K tokens | 1694 | 1847 | +9 % |
| 25 Dec | Better memory order, shorter GDN scan (patch 05) | 16K tokens | 1981 | 2165 | +9 % |
| 27 Dec | GDN scan, matrix kernel and swiglu (patches 27, 28, 31) | 32K tokens | 2283 | 2474 | **+8 %** |

In tok/s. About fifteen smaller patches of 26 December are in [every change](docs/changes.md).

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
