"""Speed of a Qwen4 server through its OpenAI streaming API, times measured by the client (any engine)."""
import argparse, json, random, threading, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--streams", default="1,2,4,8")
p.add_argument("--gen", type=int, default=400); p.add_argument("--long", type=int, default=8000); a = p.parse_args()
MODEL = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
SAMPLE = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)
CODE = "\n".join(f"def handler_{i}(request, db):\n    item = db.get('table_{i}', request.id)\n    if item is None:\n        return error(404)\n    return render(item, limit={i*7})\n" for i in range(14))
KINDS = {
 "chat": "Explain to a new colleague how a background check works in the Netherlands and what to watch out for.",
 "code": "Write a Python LRU cache with TTL, thread safety, type hints and unit tests.",
 "edit": "Return this whole file with every error(404) replaced by not_found(). Output only the code.\n\n" + CODE }
def words(n, seed):
    r = random.Random(seed); w = "river stone market engine paper window garden signal copper forest ladder winter".split()
    return " ".join(r.choice(w) + (str(r.randint(0, 99)) if r.random() < .2 else "") for _ in range(n))
def run(msgs, gen, out, i, think=False, **kw):
    body = dict(model=MODEL, messages=msgs, max_tokens=gen, stream=True, stream_options={"include_usage": True}, **SAMPLE, **kw)
    if not think: body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.time(); first = last = None; use = {}; txt = ""
    try:
        rq = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for line in urllib.request.urlopen(rq, timeout=600):
            if not line.startswith(b"data: ") or b"[DONE]" in line: continue
            d = json.loads(line[6:]); use = d.get("usage") or use
            for c in d.get("choices", []):
                s = (c["delta"].get("content") or "") + (c["delta"].get("reasoning_content") or c["delta"].get("reasoning") or "")
                if s: last = time.time(); first = first or last; txt += s
        n = use.get("completion_tokens", 0)
        out[i] = dict(ttft=first - t0, tps=(n - 1) / max(last - first, 1e-6), n=n, p=use.get("prompt_tokens", 0), t0=first, t1=last, txt=txt)
    except Exception as e: out[i] = dict(err=repr(e)[:200])
def par(jobs):
    out = [None] * len(jobs); th = [threading.Thread(target=run, args=(m, g, out, i)) for i, (m, g) in enumerate(jobs)]
    [t.start() for t in th]; [t.join() for t in th]; return out
u = lambda s: [{"role": "user", "content": s}]
par([(u("Say hi."), 16)])
for k, q in KINDS.items():
    r = [par([(u(q + f"\n(request {random.random()})"), a.gen)])[0] for _ in range(3)]
    bad = [x for x in r if "err" in x]
    print(f"{k:5s} one chat: " + (str(bad[0]) if bad else "decode %.1f T/s (median of 3: %s)" % (sorted(x["tps"] for x in r)[1], ", ".join("%.0f" % x["tps"] for x in r))), flush=True)
for n in map(int, a.streams.split(",")):
    if n == 1: continue
    ks = list(KINDS.values()); r = par([(u(ks[i % 2] + f"\n(request {random.random()})"), a.gen) for i in range(n)]); ok = [x for x in r if "err" not in x]
    if not ok: print(n, "chats failed", r[0]); continue
    span = max(x["t1"] for x in ok) - min(x["t0"] for x in ok)
    print(f"{n} chats: {sum(x['n'] for x in ok)/span:.0f} T/s in total, {sum(x['tps'] for x in ok)/len(ok):.0f} per chat, slowest first token {max(x['ttft'] for x in ok):.1f}s, failed {n-len(ok)}", flush=True)
m = u(words(int(a.long / 2.2), time.time()) + "\n\nWhich words appear above? Answer in one short sentence.")
r = par([(m, 60)])[0]
if "err" in r: print("long prompt failed", r)
else:
    print(f"long prompt: {r['p']} tokens read in {r['ttft']:.1f}s = {r['p']/r['ttft']:.0f} T/s")
    r2 = par([(m + [{"role": "assistant", "content": r["txt"]}, {"role": "user", "content": "Thanks, now name one."}], 30)])[0]
    print("follow-up first token:", "%.1fs" % r2["ttft"] if "err" not in r2 else r2)
