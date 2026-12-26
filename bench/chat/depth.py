#!/usr/bin/env python3
"""Prompt reading and replies deep in a conversation, on real text (Ruby's own source, see corpus.sh) instead of
g9-gen --depth's synthetic context. Times from the server's own timings.

For each depth (default 32K, 64K, 98K tokens) one request reads that much source code (the cold read, reported
too). Then follow-ups add NEW tokens of other source files on top of that cached prefix (default 1K, 2K, 4K), as a
coding agent's next turn does, and the card reads only the new part ("cached" shows what it reused; a follow-up that
re-read the prefix is marked REREAD and left out). Two cases:
  continue  the follow-up extends exactly what the card read last (the prefix is sent alone first, untimed): the
            speed of reading new tokens at that depth
  branch    the follow-up comes right after another follow-up, so the card first goes back to the prefix from a
            checkpoint (chat resume), as when an agent's history is re-rendered: reported as the extra milliseconds
Last, one greedy reply of --gen tokens at that depth: decode speed and a hash of its text.

  depth.py [--url http://127.0.0.1:8080/v1] [--depths 32,64,98] [--new 1,2,4] [--rounds 2] [--gen 256] [--save f.json]
"""
import argparse, hashlib, json, os, statistics, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--save")
p.add_argument("--depths", default="32,64,98"); p.add_argument("--new", default="1,2,4")
p.add_argument("--rounds", type=int, default=2); p.add_argument("--gen", type=int, default=256)
p.add_argument("--corpus", default=os.environ.get("CORPUS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus"))
a = p.parse_args()
K = 1000
DEPTHS = [int(x) * K for x in a.depths.split(",")]; NEW = [int(x) * K for x in a.new.split(",")]
model = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
root = a.url.rsplit("/v1", 1)[0]

files = sorted(os.path.relpath(os.path.join(d, f), a.corpus) for d, _, fs in os.walk(os.path.join(a.corpus, "src"))
               for f in fs if f.endswith((".h", ".cpp", ".inc", ".hip")))
if not files: raise SystemExit(f"no corpus at {a.corpus}: run corpus.sh first")
TEXT = "".join(f"// ===== {f}\n" + open(os.path.join(a.corpus, f), errors="replace").read() + "\n" for f in files)

def post(path, body, timeout=1800):
    rq = urllib.request.Request(root + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq, timeout=timeout))
def ntok(s):
    return len(post("/tokenize", {"content": s})["tokens"])
# characters per token of this text, from the server's tokenizer
sample = TEXT[:200000]; CPT = len(sample) / ntok(sample)
def cut(start, tokens, exact=False):   # about `tokens` tokens of TEXT from character `start`, ending at a line end
    cpt = CPT
    for _ in range(3 if exact else 1):   # exact: measured with the tokenizer, within 1 %
        end = TEXT.rfind("\n", start, start + int(tokens * cpt)) + 1
        if not exact: break
        n = ntok(TEXT[start:end])
        if abs(n - tokens) < tokens / 100: break
        cpt = (end - start) / n
    return TEXT[start:end], end
need = int((max(DEPTHS) + sum(NEW) * a.rounds) * CPT * 1.1)
if need > len(TEXT): raise SystemExit(f"corpus too small: {len(TEXT)} characters, need {need}")

SYS = "You are a senior C++ and HIP engineer reviewing a GPU inference engine. Answer briefly."
def chat(msgs, n, timeout=1800):
    b = dict(model=model, messages=msgs, max_tokens=n, temperature=0.0, top_k=1, stream=False,
             chat_template_kwargs=dict(enable_thinking=False))
    r = post("/v1/chat/completions", b, timeout); return r["timings"], r["choices"][0]["message"].get("content") or ""

chat([{"role": "user", "content": "Say hi."}], 4)
res = {"cpt": round(CPT, 3), "depths": {}}; tail_start = None
for D in DEPTHS:
    prefix, pend = cut(0, D, exact=True)
    tail_start = max(tail_start or 0, pend)
    base = [{"role": "system", "content": SYS}, {"role": "user", "content": "Here is part of the engine's source.\n\n" + prefix + "\nReply OK when you have read it."}]
    t, _ = chat(base, 1)
    row = dict(ctx=t["prompt_n"] + t["cache_n"], cold_pp=round(t["prompt_n"] / t["prompt_ms"] * 1e3, 1), cold_s=round(t["prompt_ms"] / 1e3, 1), new={})
    print(f"depth {row['ctx']:6d}: cold read {row['cold_pp']:7.1f} T/s ({row['cold_s']} s)", flush=True)
    base.append({"role": "assistant", "content": "OK"})
    pos = tail_start   # follow-up text always comes from after the deepest prefix, a fresh piece each time
    ask = lambda chunk: base + [{"role": "user", "content": "More files:\n\n" + chunk + "\nWhich of these files is longest? Name only."}]
    ms_cont = {}
    for N in NEW:
        sp = []; cached = []; rr = 0; ms = []
        for r in range(a.rounds):
            chunk, pos = cut(pos, N)
            chat(base[:-1], 1)                      # back to exactly the prefix
            t, _ = chat(ask(chunk), 1)
            if t["prompt_n"] > N * 1.5 + 512: rr += 1; continue   # the prefix was read again: not a follow-up
            sp.append(t["prompt_n"] / t["prompt_ms"] * 1e3); cached.append(t["cache_n"]); ms.append(t["prompt_ms"] / t["prompt_n"])
        ms_cont[N] = statistics.median(ms) if ms else None
        row["new"][N] = dict(pp=round(statistics.median(sp), 1) if sp else None, runs=[round(x, 1) for x in sp], cached=min(cached) if cached else None, reread=rr)
        print(f"  +{N:5d} new: {row['new'][N]['pp'] or 0:7.1f} T/s  ({', '.join('%.0f' % x for x in sp)})  cached {row['new'][N]['cached']}" + (f"  REREAD x{rr}" if rr else ""), flush=True)
    N = NEW[0]; extra = []
    for r in range(a.rounds):                       # branch: right after a follow-up (the last one above, then each other)
        chunk, pos = cut(pos, N)
        t, _ = chat(ask(chunk), 1)
        if ms_cont[N] and t["prompt_n"] <= N * 1.5 + 512: extra.append(t["prompt_ms"] - ms_cont[N] * t["prompt_n"])
    row["branch_ms"] = round(statistics.median(extra), 1) if extra else None
    print(f"  branch: +{row['branch_ms']} ms to go back to the prefix ({', '.join('%.0f' % x for x in extra)})", flush=True)
    if a.gen:
        chunk, _ = cut(tail_start, 1000)
        t, txt = chat(base + [{"role": "user", "content": "More files:\n\n" + chunk + "\nExplain step by step what the first file above does and how it fits the engine."}], a.gen)
        row["tg"] = round(t["predicted_per_second"], 1); row["gen"] = t["predicted_n"]; row["text"] = hashlib.sha256(txt.encode()).hexdigest()[:10]
        row["acc"] = round(t.get("draft_accepted_per_cycle", 0), 2)
        print(f"  reply at depth: {row['tg']:6.1f} T/s, {row['gen']} tokens, {row['acc']} drafts a cycle, text {row['text']}", flush=True)
    res["depths"][D] = row
if a.save: json.dump(res, open(a.save, "w"), indent=1)
