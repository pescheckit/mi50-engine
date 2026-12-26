#!/usr/bin/env python3
"""Every chat bench against one server, results in one JSON: suite.py [--url ...] [--only seeds,agent] [--save f.json]

  seeds    seeds.py   short chats, fixed seeds: speed and reply hashes
  code     code.py    six programming tasks as a coding agent sends them: speed, hashes, does the Python compile
  agent    agent.py   --replay: a coding agent 50-80K tokens deep, 2 seeds and greedy: decode, follow-up prompts, hashes
  answers  answers.py right answers: maths, Dutch, effort off, tool calls, an image, a needle; seeded
  prefill  prefill.py fresh prompts of 1-32K tokens and new agent conversations (first token)
  depth    depth.py   real-text prompt reading of 1-4K new tokens on 32-98K cached tokens, and a reply at each depth

Default: all but depth (about 15 minutes on one card); SUITE or --only picks others. agent and depth need the
corpus (corpus.sh, fetched on first use). A bench that fails is recorded with its error and the rest still run;
answers failing a check is a result (passed: false), not an error. ab.py runs this for every arm.
"""
import argparse, json, os, subprocess, sys, tempfile, time

d = os.path.dirname(os.path.abspath(__file__))
BENCHES = {"seeds": ["seeds.py"], "code": ["code.py"], "agent": ["agent.py", "--replay", "--seeds", "2", "--greedy", "1", "--quiet"],
           "answers": ["answers.py"], "prefill": ["prefill.py"], "depth": ["depth.py"]}
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--save")
p.add_argument("--only", default=os.environ.get("SUITE", "seeds,code,agent,answers,prefill")); a = p.parse_args()
names = a.only.replace(" ", ",").replace(".py", "").split(",")
if {"agent", "depth"} & set(names):
    os.environ.setdefault("CORPUS", os.path.join(d, "corpus"))
    subprocess.run([os.path.join(d, "corpus.sh"), os.environ["CORPUS"]], check=True, stdout=subprocess.DEVNULL)
out = {}
for n in filter(None, names):
    print(f"--- {n}", flush=True)
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        t = time.time()
        r = subprocess.run([sys.executable, os.path.join(d, BENCHES[n][0]), "--url", a.url, "--save", f.name] + BENCHES[n][1:])
        try: out[n] = json.load(open(f.name))
        except ValueError: out[n] = {"error": f"exit {r.returncode}, no result"}
        out[n]["seconds"] = round(time.time() - t)
if a.save: json.dump(out, open(a.save, "w"), indent=1)
sys.exit(1 if any("error" in v for v in out.values()) else 0)
