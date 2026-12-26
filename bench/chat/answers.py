#!/usr/bin/env python3
"""Does an engine answer right? Maths, Dutch, effort off, a tool call, an image, a needle in a long prompt,
and a streamed tool call. Any OpenAI-compatible server: answers.py [--url http://127.0.0.1:8080/v1] [--seed 1] [--save f.json]
Production sampling with a fixed seed, so two arms that write the same text pass or fail the same checks.
Exits 1 when a check fails."""
import argparse, base64, json, struct, sys, time, urllib.request, zlib
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--seed", type=int, default=1)
p.add_argument("--save"); a = p.parse_args()
MODEL = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
fails = []
def ask(msgs, **k):
    b = dict(model=MODEL, messages=msgs, max_tokens=4000, temperature=1.0, top_p=.95, top_k=20, min_p=0, seed=a.seed, **k)
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    return r["choices"][0], r["usage"], time.time() - t
def check(name, ok, c, u, dt):
    m = c["message"]; th = m.get("reasoning_content") or m.get("reasoning") or ""
    print(f"{'PASS' if ok else 'FAIL'} {name}: [{c['finish_reason']}] {u['prompt_tokens']} in, {u['completion_tokens']} out, {dt:.1f}s, thinking {len(th)} chars\n     {(m.get('content') or '')[:220]!r}" + (f"\n     {json.dumps(m['tool_calls'])[:300]}" if m.get("tool_calls") else ""), flush=True)
    if not ok: fails.append(name)
q = lambda s: [dict(role="user", content=s)]
r = ask(q("What is 89 * 97? Answer with the number only.")); check("maths 8633", "8633" in (r[0]["message"]["content"] or ""), *r)
r = ask(q("Leg in twee zinnen uit wat een VPN doet.")); check("Dutch", any(w in (r[0]["message"]["content"] or "").lower() for w in (" een ", "verbinding", "internet")), *r)
r = ask(q("Capital of Australia? One word."), reasoning_effort="off"); m = r[0]["message"]
check("effort off: no thinking, Canberra", "canberra" in (m.get("content") or "").lower() and len(m.get("reasoning_content") or m.get("reasoning") or "") < 50, *r)
tools = [dict(type="function", function=dict(name="read_file", description="Read a file", parameters=dict(type="object", properties=dict(path=dict(type="string"), limit=dict(type="integer")), required=["path"])))]
r = ask(q("Show me the first 20 lines of /etc/hosts"), tools=tools); tc = r[0]["message"].get("tool_calls") or []
check("tool call read_file(/etc/hosts)", bool(tc) and tc[0]["function"]["name"] == "read_file" and "/etc/hosts" in tc[0]["function"]["arguments"] and r[0]["finish_reason"] == "tool_calls", *r)
if tc:
    msgs = q("Show me the first 20 lines of /etc/hosts") + [r[0]["message"], dict(role="tool", tool_call_id=tc[0]["id"], content="127.0.0.1 localhost\n192.0.2.10 build-box\n")]
    r = ask(msgs, tools=tools); check("tool result used", "build-box" in (r[0]["message"]["content"] or ""), *r)
w = h = 224; raw = b"".join(b"\0" + b"".join((b"\xff\0\0" if x < 112 else b"\0\0\xff") for x in range(w)) for _ in range(h))
ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")
try:
    r = ask([dict(role="user", content=[dict(type="text", text="Which colours are left and right in this image? Answer like: left X, right Y."), dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(png).decode()))])])
    c = (r[0]["message"]["content"] or "").lower(); check("image: red left, blue right", c.find("red") >= 0 and c.find("blue") > c.find("red"), *r)
except Exception as e: print("FAIL image:", repr(e)[:300]); fails.append("image")
doc = " ".join(f"Note {i}: shelf {i*7%997} holds part {i*13%991}." for i in range(3200)); doc = doc[:len(doc)//2] + " The secret launch code is MANGO-4471. " + doc[len(doc)//2:]
r = ask(q(doc + "\n\nWhat is the secret launch code?")); check("needle in a long prompt", "MANGO-4471" in (r[0]["message"]["content"] or ""), *r)
b = dict(model=MODEL, messages=q("Read the file /srv/notes.txt"), tools=tools, stream=True, max_tokens=2000, temperature=1.0, top_p=.95, top_k=20, min_p=0, seed=a.seed)
calls = {}; fin = None
for l in urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600):
    if not l.startswith(b"data: ") or b"[DONE]" in l: continue
    for c in json.loads(l[6:]).get("choices", []):
        fin = c.get("finish_reason") or fin
        for t in c["delta"].get("tool_calls") or []:
            e = calls.setdefault(t.get("index", 0), {"name": "", "args": ""}); f = t.get("function") or {}
            e["name"] += f.get("name") or ""; e["args"] += f.get("arguments") or ""
ok = bool(calls) and calls[0]["name"] == "read_file" and json.loads(calls[0]["args"]).get("path") == "/srv/notes.txt"
print(f"{'PASS' if ok else 'FAIL'} streamed tool call: {calls} finish {fin}"); ok or fails.append("streamed tool call")
print("ALL PASS" if not fails else f"FAILED: {fails}")
if a.save: json.dump(dict(passed=not fails, fails=fails), open(a.save, "w"))
sys.exit(1 if fails else 0)
