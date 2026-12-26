#!/usr/bin/env python3
"""A/B for changes that must not change the replies: fixed prompts and seeds, Qwen's recommended sampling.

Every reply is hashed, so two builds or settings that print the same hashes wrote the same text, and the
speeds then compare the same work. Run on the box: seeds.py [--url ...] [--save out.json]
"""
import argparse, hashlib, json, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--save"); p.add_argument("--gen", type=int, default=500)
p.add_argument("--seeds", type=int, default=3); a = p.parse_args()
CODE = "\n".join(f"def handler_{i}(request, db):\n    item = db.get('table_{i}', request.id)\n    if item is None:\n        return error(404)\n    return render(item, limit={i*7})\n" for i in range(14))
Q = {"chat": ["Explain to a new colleague how a background check works in the Netherlands.", "What should I watch out for when I buy a used electric car?"],
     "dutch": ["Schrijf een vriendelijke mail aan een klant over een vertraging van twee weken.", "Leg uit hoe een hypotheek werkt voor iemand die nog nooit een huis kocht."],
     "code": ["Write a Python LRU cache with TTL, thread safety, type hints and unit tests.", "Write a TypeScript React table with sorting, filtering and pagination."],
     "edit": ["Return this whole file with every error(404) replaced by not_found(). Output only the code.\n\n" + CODE]}
model = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
def one(q, seed, think):
    b = dict(model=model, messages=[dict(role="user", content=q)], max_tokens=a.gen, stream=True, stream_options=dict(include_usage=True), seed=seed,
             temperature=1.0, top_p=.95, top_k=20, min_p=0, chat_template_kwargs=dict(enable_thinking=think))
    first = last = None; t = ""; n = 0
    for l in urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600):
        if not l.startswith(b"data: ") or b"[DONE]" in l: continue
        d = json.loads(l[6:]); n = (d.get("usage") or {}).get("completion_tokens", n)
        for c in d.get("choices", []):
            s = (c["delta"].get("content") or "") + (c["delta"].get("reasoning_content") or c["delta"].get("reasoning") or "")
            if s: last = time.time(); first = first or last; t += s
    return n, (last - first) if first else 1e-9, t
one("Say hi.", 1, False); res = {}
for kind, qs in list(Q.items()) + [("think", Q["chat"])]:
    n = s = 0; h = hashlib.sha256()
    for q in qs:
        for seed in range(1, a.seeds + 1):
            k, dt, t = one(q, seed, kind == "think"); n += k - 1; s += dt; h.update(t.encode())
    res[kind] = dict(tps=round(n / s, 1), tokens=n, text=h.hexdigest()[:10]); print(f"{kind:6s} {n/s:6.1f} T/s  {n:5d} tokens  text {res[kind]['text']}", flush=True)
if a.save: json.dump(res, open(a.save, "w"), indent=1)
