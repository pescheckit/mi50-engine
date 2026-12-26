#!/usr/bin/env python3
"""Prompt reading (prefill): speed at several lengths, and the coding-agent case where a new conversation starts
with the same long system prompt and tools as the last one. Times from the server's own timings.
prefill.py [--url http://127.0.0.1:8080/v1] [--lengths 1000,4000,16000,32000] [--rounds 2] [--save f.json]"""
import argparse, json, random, statistics, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--lengths", default="1000,4000,16000,32000")
p.add_argument("--rounds", type=int, default=2); p.add_argument("--save"); a = p.parse_args(); res = {}
MODEL = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
W = "river stone market engine paper window garden signal copper forest ladder winter".split()
def text(n, seed):   # about n tokens, never seen before (a new seed each call)
    r = random.Random(seed); return " ".join(r.choice(W) + str(r.randint(0, 999)) for _ in range(int(n / 2.4)))
def ask(msgs, tools=None):
    b = dict(model=MODEL, messages=msgs, max_tokens=1, temperature=1.0, top_p=.95, top_k=20)
    if tools: b["tools"] = tools
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
    tm = r.get("timings") or {}; return tm.get("prompt_n", r["usage"]["prompt_tokens"]), tm.get("prompt_ms", (time.time() - t) * 1e3), time.time() - t
ask([dict(role="user", content="hi")])
for n in map(int, a.lengths.split(",")):
    s = []
    for i in range(a.rounds):
        pn, ms, _ = ask([dict(role="user", content=text(n, time.time_ns()) + "\nSummarise in one word.")]); s.append(pn / ms * 1e3)
    print(f"prefill {pn:6d} tokens: {statistics.median(s):6.0f} T/s  ({', '.join('%.0f' % x for x in s)})", flush=True)
    res[f"pp{n // 1000}k"] = round(statistics.median(s), 1)
# coding agent: ~10k tokens of system prompt and tools, the same for every new conversation
sysp = "You are a coding agent. Rules:\n" + "\n".join(f"{i}. " + text(60, i) for i in range(160))
tools = [dict(type="function", function=dict(name=f"tool_{i}", description=text(40, 1000 + i), parameters=dict(type="object", properties=dict(arg=dict(type="string", description=text(15, 2000 + i))), required=["arg"]))) for i in range(25)]
ttft = []
for i in range(3):
    pn, ms, wall = ask([dict(role="system", content=sysp), dict(role="user", content=f"Task {i}: " + text(200, time.time_ns()))], tools); ttft.append(wall)
    print(f"new agent conversation {i + 1}: {pn} tokens, read {ms/1e3:.1f}s, first token after {wall:.1f}s", flush=True)
print(f"agent: first conversation {ttft[0]:.1f}s, next ones {statistics.mean(ttft[1:]):.1f}s")
res["agent_first_s"] = round(ttft[0], 2); res["agent_next_s"] = round(statistics.mean(ttft[1:]), 2)
if a.save: json.dump(res, open(a.save, "w"), indent=1)
