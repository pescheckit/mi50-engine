#!/usr/bin/env python3
"""Several coding-agent conversations at once: what one card's speed does when its neighbours are busy, and what the
router does with more conversations than free cards.

Each conversation is agent-like: a system prompt and tools, --ctx tokens of source files read through tool calls
(Ruby's source, see corpus.sh), then --turns follow-ups that each add a ~2K-token tool result and an ask and get a
greedy reply of up to --gen tokens (thinking off). Conversations differ in their task, so the router sees each as
its own. Speeds are the server's own timings; "wait" is the time before the server started on the request (in the
router's queue or behind another request), from the client's clock.

  load.py --urls http://A:8080,http://B:8080     one conversation per server, all at once, then each alone
  load.py --router http://R:5000 --convs 4       --convs conversations at once through a router; with its /status,
                                                 which card took each turn and whether the turn found its cache there
  load.py --cards 6,7 [--convs 4]                both on the box, in one go: takes the cards from their servers when
                                                 idle, runs test servers with their exact setup (cards.py), the
                                                 --urls test on them, then a private copy of the production router
                                                 (--router-dir) in front of just those cards for the --router test,
                                                 and gives the cards back. Shared router and other cards untouched.
"""
import argparse, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--urls"); p.add_argument("--router"); p.add_argument("--convs", type=int, default=4)
p.add_argument("--ctx", type=int, default=30000); p.add_argument("--turns", type=int, default=3); p.add_argument("--gen", type=int, default=400)
p.add_argument("--tag", default="load.py test traffic"); p.add_argument("--save")
p.add_argument("--cards"); p.add_argument("--router-dir", default=os.environ.get("ROUTER_DIR"),
               help="folder with llama_router.py; several to compare: name=dir,name=dir (run one after the other, caches emptied between)")
p.add_argument("--no-direct", action="store_true", help="--cards: skip the together/alone test")
p.add_argument("--long-gen", type=int, default=0, help="conversation 0 writes this many tokens a turn (a long reply on its card)")
p.add_argument("--phase", default="both", choices=["together", "alone", "both"])
p.add_argument("--corpus", default=os.environ.get("CORPUS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus"))
a = p.parse_args()
files = sorted(os.path.relpath(os.path.join(d, f), a.corpus) for d, _, fs in os.walk(os.path.join(a.corpus, "src"))
               for f in fs if f.endswith((".h", ".cpp", ".inc", ".hip")))
if not files: raise SystemExit(f"no corpus at {a.corpus}: run corpus.sh first")
CPT = 3.0   # characters per token of this source, near enough for sizing
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

def conversation(c):
    """messages before the first follow-up, and the follow-up turns, for conversation c (a different file set each)"""
    m = [{"role": "system", "content": f"You are a coding agent in a C++/HIP repository. ({a.tag})"},
         {"role": "user", "content": f"Task {c}: read the code and then answer my questions about it briefly."}]
    order = files[c * 7 % len(files):] + files[:c * 7 % len(files)]; size = 0; i = 0
    while size < a.ctx * CPT:
        f = order[i]; i += 1; txt = open(os.path.join(a.corpus, f), errors="replace").read()[:40000]; size += len(txt)
        m += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f})}}]},
              {"role": "tool", "tool_call_id": f"c{i}", "content": txt}]
    turns = []
    for k in range(a.turns):
        f = order[i + k]; txt = open(os.path.join(a.corpus, f), errors="replace").read()[:6000]
        turns.append([{"role": "assistant", "content": "", "tool_calls": [{"id": f"t{k}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f})}}]},
                      {"role": "tool", "tool_call_id": f"t{k}", "content": txt},
                      {"role": "user", "content": f"What does {f} do, and what would you change in it? Answer in text, no tools."}])
    return m, turns

def ask(url, msgs, n):
    b = dict(model=MODEL, messages=msgs, tools=TOOLS, max_tokens=n, temperature=0.0, top_k=1, chat_template_kwargs=dict(enable_thinking=False))
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
    wall = time.time() - t0; t = r["timings"]
    return r["choices"][0]["message"], dict(wall=wall, wait=max(0, wall - (t["prompt_ms"] + t["predicted_ms"]) / 1e3), new=t["prompt_n"], cached=t["cache_n"],
                                            pp=t["prompt_n"] / max(t["prompt_ms"], 1e-9) * 1e3, gen=t["predicted_n"], tg=t["predicted_per_second"],
                                            prompt_s=t["prompt_ms"] / 1e3)

def run_conv(c, url, out, warm=True):
    m, turns = conversation(c); rows = []
    t0 = time.time(); msg, r = ask(url, m, 1); r.update(conv=c, turn="read", start=t0 - T0); rows.append(r)
    for k, t in enumerate(turns):
        m = m + t; t0 = time.time(); msg, r = ask(url, m, a.long_gen if c == 0 and a.long_gen else a.gen); r.update(conv=c, turn=k, start=t0 - T0); rows.append(r)
        m = m + [{"role": "assistant", "content": msg.get("content") or ""}]
    out[c] = rows

def together(jobs):
    out = {}; th = [threading.Thread(target=run_conv, args=(c, u, out)) for c, u in jobs]
    [x.start() for x in th]; [x.join() for x in th]; return out

def show(title, out):
    print(title)
    for c, rows in sorted(out.items()):
        for r in rows:
            print(f"  conv {c} {str(r['turn']):4s} at {r['start']:6.1f}s  wait {r['wait']:5.1f}s  new {r['new']:6d} (cached {r['cached']:6d}) {r['pp']:6.0f} T/s"
                  + (f"  gen {r['gen']:4d} {r['tg']:6.1f} T/s" if r['turn'] != 'read' else "") + f"  {r['wall']:5.1f}s", flush=True)
    f = [r for rows in out.values() for r in rows if r["turn"] != "read"]
    s = dict(tg=round(statistics.median(r["tg"] for r in f), 1), pp=round(statistics.median(r["pp"] for r in f), 1),
             wait_max=round(max(r["wait"] for rows in out.values() for r in rows), 1), rereads=sum(r["new"] > 4 * a.ctx / 10 for r in f))
    print(f"  follow-ups: decode {s['tg']} T/s, new prompt {s['pp']} T/s (medians), longest wait {s['wait_max']}s, follow-ups that re-read the history {s['rereads']}", flush=True)
    return s

def on_cards():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cards import Card, sh, inspect
    cards = [Card(int(n), test=f"load-card{n}") for n in a.cards.split(",")]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped")); signal.signal(signal.SIGHUP, lambda *_: sys.exit("stopped"))
    taken = []
    try:
        for c in cards: c.take(); taken.append(c)
        for c in cards:
            if not c.start(c.image, {}): sys.exit(f"test server on card {c.n} did not start")
        net = cards[0].net
        args = [sys.executable, os.path.abspath(__file__), "--urls", ",".join(c.url(c.test) for c in cards), "--ctx", str(a.ctx),
                "--turns", str(a.turns), "--gen", str(a.gen), "--corpus", a.corpus]
        sv = (a.save or "/tmp/load") + ".direct"
        if not a.no_direct: direct(cards, args, sv, sh)
        if not a.router_dir: sys.exit("--router-dir (or ROUTER_DIR): the folder holding llama_router.py")
        dirs = [x.split("=", 1) if "=" in x else (os.path.basename(x.rstrip("/")), x) for x in a.router_dir.split(",")]
        summ = {}
        for name, rdir in dirs:
            for c in cards:   # empty caches: every router starts from the same state
                sh("docker", "restart", c.test); c.wait(c.test)
            sh("docker", "rm", "-f", "load-router", check=False)
            sh("docker", "run", "-d", "--name", "load-router", f"--network={net}", "-v", f"{os.path.abspath(rdir)}:/app:ro",
               "-e", "BACKENDS=" + ",".join(f"http://{c.test}:8080" for c in cards), "python:3.14-slim",
               "sh", "-c", "pip install -q aiohttp==3.14.3 && exec python3 /app/llama_router.py")
            ip = inspect("container", "load-router")["NetworkSettings"]["Networks"][net]["IPAddress"]
            for _ in range(90):
                try:
                    if all(x["up"] for x in json.load(urllib.request.urlopen(f"http://{ip}:5000/status", timeout=3))["cards"]): break
                except OSError: pass
                time.sleep(2)
            print(f"===== router {name} ({rdir})", flush=True)
            f = (a.save or "/tmp/load") + f".router-{name}"
            subprocess.run([sys.executable, os.path.abspath(__file__), "--router", f"http://{ip}:5000", "--convs", str(a.convs), "--ctx", str(a.ctx),
                            "--turns", str(a.turns), "--gen", str(a.gen), "--long-gen", str(a.long_gen), "--corpus", a.corpus, "--save", f])
            summ[name] = json.load(open(f))["router"]
        if len(summ) > 1:
            print("router comparison:")
            for name, x in summ.items():
                print(f"  {name:8s} total {x['total']:6.1f}s  waits {x['wait_sum']:6.1f}s (longest {x['wait_max']:5.1f}s)  moves {x['moves']}  "
                      f"re-read {x['reread_tokens']} tokens in {x['rereads']} follow-ups  follow-up time {x['followup_s']:6.1f}s", flush=True)
    finally:
        sh("docker", "rm", "-f", "load-router", check=False)
        for c in taken: c.give()

def direct(cards, args, sv, sh):
        subprocess.run(args + ["--phase", "together", "--save", sv + "1"])
        for c in cards:   # empty caches, so the alone phase reads what the together phase read
            sh("docker", "restart", c.test); c.wait(c.test)
        subprocess.run(args + ["--phase", "alone", "--save", sv + "2"])
        t1, t2 = json.load(open(sv + "1")), json.load(open(sv + "2"))
        cmp = compare({int(k): v for k, v in t1["together_rows"].items()}, {int(k): v for k, v in t2["alone_rows"].items()})
        print(f"busy neighbours, same turns at once against alone ({cmp['pairs']} pairs): decode {cmp['tg']:+.1f} %, prompt reading {cmp['pp']:+.1f} %", flush=True)
        json.dump(dict(together=t1, alone=t2, compare=cmp), open(sv, "w"), indent=1)

MODEL = None if a.cards else json.load(urllib.request.urlopen((a.router or a.urls.split(",")[0]) + "/v1/models", timeout=20))["data"][0]["id"]
T0 = time.time(); res = {}
def compare(tog, alone):
    """the same turns at once and alone: ratio of each turn's speeds (greedy, same prompts, so the same work)"""
    tg, pp = [], []
    for c, rows in tog.items():
        for r, s in zip(rows, alone.get(c, [])):
            if r["new"] != s["new"] or r["gen"] != s["gen"]: continue   # not the same work (a cache differed)
            pp.append(r["pp"] / s["pp"])
            if r["turn"] != "read": tg.append(r["tg"] / s["tg"])
    f = lambda v: round((statistics.mean(v) - 1) * 100, 1) if v else None
    return dict(tg=f(tg), pp=f(pp), pairs=len(pp))

if a.cards: on_cards(); sys.exit()
if a.urls:   # each phase needs servers with empty caches (on_cards restarts them in between)
    urls = a.urls.split(",")
    if a.phase in ("together", "both"):
        res["together_rows"] = together(list(enumerate(urls))); res["together"] = show(f"{len(urls)} conversations at once, one per server", res["together_rows"])
    if a.phase in ("alone", "both"):
        res["alone_rows"] = {}
        for c, u in enumerate(urls):
            T0 = time.time(); o = together([(c, u)]); res["alone_rows"].update(o); res[f"alone{c}"] = show(f"conversation {c} alone on {u}", o)
if a.router:
    before = len(json.load(urllib.request.urlopen(a.router + "/status", timeout=10)).get("done", []))
    out = together([(c, a.router) for c in range(a.convs)]); res["router"] = show(f"{a.convs} conversations at once through {a.router}", out)
    st = json.load(urllib.request.urlopen(a.router + "/status", timeout=10)); done = st.get("done", [])[before:]
    print("router's own record (card, queued s, first token s, prompt tokens, % cached):")
    for d in done:
        print(f"  #{d['id']:4d} {d['card']:12s} queued {d['queued']:5.1f}  first token {d['ttft']:5.1f}  prompt {d['prompt']:6d}  cached {d['cached']:3d} %  gen {d['gen']}")
    res["router_done"] = done
    # which card took each turn: the router's record with the same prompt size (the turns all differ in size)
    rows = [r for c in sorted(out) for r in out[c]]; left = list(done)
    for r in rows:
        d = next((d for d in left if d["prompt"] == r["new"] + r["cached"]), None)
        r["card"] = d["card"] if d else "?"
        if d: left.remove(d)
    moves = 0
    print("per turn: card, wait, re-read, time")
    for c in sorted(out):
        prev = None
        for r in out[c]:
            mv = prev is not None and r["card"] != prev; moves += mv; prev = r["card"]
            rr = r["new"] if r["turn"] != "read" and r["new"] > 4 * a.ctx / 10 else 0
            print(f"  conv {c} {str(r['turn']):4s} {r['card']:12s} wait {r['wait']:5.1f}s  re-read {rr:6d}  total {r['wall']:5.1f}s" + ("  MOVED" if mv else ""))
    f = [r for r in rows if r["turn"] != "read"]
    res["router"].update(moves=moves, total=round(max(r["start"] + r["wall"] for r in rows), 1), wait_sum=round(sum(r["wait"] for r in rows), 1),
                         reread_tokens=sum(r["new"] for r in f if r["new"] > 4 * a.ctx / 10), followup_s=round(sum(r["wall"] for r in f), 1), rows=out)
if a.save: json.dump(res, open(a.save, "w"), indent=1)
