#!/usr/bin/env python3
"""A/B of images or settings on one card, with the card's full production setup, in one table.

  ab.py [--card 7] [--repeats 2] [--only seeds,code,agent,answers] ARM ARM ...
  ARM: "name=IMAGE [VAR=value ...]"; IMAGE "-" is the image the card serves now. VAR= (empty) unsets a variable.
  (ab.sh's old "name|image|-e VAR=x" form works too.)

  ab.py "prod=-" "new=mi50/ruby:dev"                 # two images
  ab.py --repeats 3 "off=-" "on=- G9_QSA_QG=1024"    # one setting

Every arm runs the way the serving container does (SERVING, default gpu-{n}: its mounts, devices, its own
environment with MODEL, MMPROJ, ALIAS, ARGS...; the image's own defaults come from the arm's image, so a new image's
defaults are not overwritten by the old one's). The card is taken when it is idle (no request in flight on it), its
server stopped, and started again at the end, also after a failure or Ctrl-C.

Each repeat starts a fresh container per arm, in alternating order (A B, B A, ...), and runs suite.py on it. The
table shows per arm the median over repeats and the spread (max - min, % of the median), and B against A: a
difference within the spread is noise (no "*"). Reply hashes must match across all repeats and arms for a speed
change to be the same work. Results: RESULTS/ab-<time>/ (per run JSON, server logs, table.txt).
"""
import argparse, json, os, re, signal, statistics, subprocess, sys, time
from cards import Card, sh

B = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("arms", nargs="*"); p.add_argument("--card", type=int, default=int(os.environ.get("CARD", 7)))
p.add_argument("--repeats", type=int, default=2); p.add_argument("--only", default=os.environ.get("SUITE", "seeds,code,agent,answers"))
p.add_argument("--floor", type=float, default=1.0, help="a difference below this %% is never marked (default 1)")
p.add_argument("--serving", default=os.environ.get("SERVING") or "gpu-{n}")
p.add_argument("--status-url", default=os.environ.get("STATUS_URL", "http://127.0.0.1:5001/status"))
p.add_argument("--table", nargs="+", metavar="RUN.json", help="only print the table of earlier runs (name.r<k>.json files)")
a = p.parse_args()


def parse_arm(s):
    if "|" in s:   # the old ab.sh form: "name|image|-e VAR=x -e VAR2=y"
        name, img, env = (s.split("|", 2) + ["", ""])[:3]
        s = f"{name}={img or '-'} " + " ".join(w for w in env.split() if w != "-e")
    name, _, rest = s.partition("="); w = rest.split()
    if not name or not w: sys.exit(f"bad arm {s!r}: name=IMAGE [VAR=value ...]")
    return name, w[0], dict(x.split("=", 1) for x in w[1:])


# ---------------------------------------------------------------- the table
def flat(r):
    """suite.py JSON -> ({metric: speed}, {key: reply hash}, {check: ok})"""
    sp, hs, ok = {}, {}, {}
    for k, v in (r.get("seeds") or {}).items():
        if isinstance(v, dict) and "tps" in v: sp[f"short {k}"] = v["tps"]; hs[f"seeds {k}"] = v["text"]
    for k, v in (r.get("code") or {}).items():
        if isinstance(v, dict) and "tps" in v:
            sp[f"code {k}"] = v["tps"]
            if "text" in v: hs[f"code {k}"] = v["text"]; ok[f"code {k} compiles"] = v["ok"]
    g = r.get("agent") or {}
    if "tg" in g:
        sp["agent decode"] = g["tg"]; sp["agent drafts/cycle"] = g.get("acc"); sp["agent follow-up prompt"] = g["pp_followup"]
        sp["agent first prompt"] = g.get("pp_first")
        for rn, x in g["runs"].items(): hs[f"agent {rn}"] = x["text"]
        ctx = [t["ctx"] for x in g["runs"].values() for t in x["turns"]]
        sp["agent context max (tokens)"] = max(ctx)
    for k, v in (r.get("prefill") or {}).items():
        if k.startswith("pp"): sp[f"prefill {k}"] = v
        elif k == "agent_first_s": sp["new agent chat, 1st token (s)"] = v
        elif k == "agent_next_s": sp["next agent chat, 1st token (s)"] = v
    for D, x in ((r.get("depth") or {}).get("depths") or {}).items():
        dk = f"{int(D) // 1000}K"
        sp[f"depth {dk} cold read"] = x["cold_pp"]
        for N, y in x["new"].items(): sp[f"depth {dk} +{int(N) // 1000}K new"] = y["pp"]
        if x.get("branch_ms") is not None: sp[f"depth {dk} branch extra (ms)"] = x["branch_ms"]
        if "tg" in x: sp[f"depth {dk} reply"] = x["tg"]; hs[f"depth {dk} reply"] = x["text"]
    if "answers" in r: ok["answers.py"] = "pass" if r["answers"].get("passed") else "FAIL " + ",".join(r["answers"].get("fails") or [r["answers"].get("error", "")])
    for k, v in r.items():
        if isinstance(v, dict) and "error" in v: ok[f"{k} ran"] = v["error"]
    return {k: v for k, v in sp.items() if v is not None}, hs, ok


def table(runs, names):
    """runs: {arm: [suite JSON per repeat]}"""
    F = {n: [flat(r) for r in runs[n]] for n in names}
    out = []; w = 34; fmt = lambda v: f"{v:>14.2f}" if abs(v) < 10 else f"{v:>14.1f}"
    metrics = list(dict.fromkeys(m for n in names for f in F[n] for m in f[0]))
    head = f"{'':{w}s}" + "".join(f"{n + ' (x' + str(len(F[n])) + ')':>22s}" for n in names) + "".join(f"{n + ' vs ' + names[0]:>16s}" for n in names[1:])
    out += [head, f"{'speed, T/s (median, spread %)':{w}s}"]
    for m in metrics:
        vals = {n: [f[0][m] for f in F[n] if m in f[0]] for n in names}
        med = {n: statistics.median(v) if v else None for n, v in vals.items()}
        spr = {n: (max(v) - min(v)) / med[n] * 100 if v and med[n] else 0 for n, v in vals.items()}
        row = f"  {m:{w - 2}s}" + "".join(f"{fmt(med[n])} ({spr[n]:4.1f})" if med[n] is not None else f"{'-':>22s}" for n in names)
        for n in names[1:]:
            if med[n] is None or not med[names[0]]: row += f"{'-':>16s}"; continue
            d = (med[n] / med[names[0]] - 1) * 100
            real = abs(d) > max(spr[n], spr[names[0]], a.floor) and min(len(vals[n]), len(vals[names[0]])) > 1
            row += f"{d:>+14.1f}%" + ("*" if real else " ")
        out.append(row)
    out.append(f"{'reply hashes (every repeat of every arm)':{w}s}")
    keys = list(dict.fromkeys(k for n in names for f in F[n] for k in f[1])); bad = 0
    for k in keys:
        per = {n: [f[1].get(k) for f in F[n]] for n in names}; allv = {h for v in per.values() for h in v}
        if len(allv) == 1: out.append(f"  {k:{w - 2}s}  same  {next(iter(allv))}"); continue
        bad += 1; out.append(f"  {k:{w - 2}s}  DIFFERENT  " + "  ".join(f"{n}: {' '.join(str(h) for h in v)}" for n, v in per.items()))
    out.append(f"{'checks':{w}s}")
    for k in dict.fromkeys(k for n in names for f in F[n] for k in f[2]):
        cell = lambda v: f"{v[0]} (all {len(v)})" if len(set(v)) == 1 else " / ".join(v)
        out.append(f"  {k:{w - 2}s}" + "".join(f"{cell([str(f[2].get(k, '-')) for f in F[n]]):>22s}" for n in names))
    out.append("IDENTICAL replies in all arms" if not bad else f"{bad} reply hash(es) DIFFER: the arms did not do the same work")
    out.append(f"* = difference larger than the spread of either arm's repeats and than {a.floor} % (the run-to-run noise of an A/A test)")
    out.append("speeds in T/s; (s) and (ms) rows are times: lower is better")
    return "\n".join(out)


if a.table:
    runs = {}
    for f in a.table:
        runs.setdefault(re.sub(r"\.r\d+\.json$", "", os.path.basename(f)), []).append(json.load(open(f)))
    print(table(runs, list(runs))); sys.exit()
if len(a.arms) < 1: p.error("give at least one arm")
arms = [parse_arm(s) for s in a.arms]; names = [x[0] for x in arms]
if len(set(names)) != len(names): sys.exit("arm names must differ")
card = Card(a.card, a.serving, a.status_url)
arms = [(n, card.image if img == "-" else img, env) for n, img, env in arms]
res_dir = os.path.join(os.environ.get("RESULTS", os.path.expanduser("~/mi50-results")), time.strftime("ab-%Y%m%d-%H%M%S"))
os.makedirs(res_dir)
with open(os.path.join(res_dir, "arms.txt"), "w") as f:
    for n, img, env in arms:
        digest = sh("docker", "image", "inspect", "-f", "{{.Id}}", img, check=False)
        line = f"{n}: {img} ({digest[:19]}) " + " ".join(f"{k}={v}" for k, v in env.items())
        f.write(line + "\n"); print(line)
    f.write(f"card {a.card}, base environment from {card.serving}: " + " ".join(f"{k}={v}" for k, v in card.env.items()) + "\n")
runs = {n: [] for n in names}
signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))   # a kill still gives the card back
signal.signal(signal.SIGHUP, lambda *_: sys.exit("stopped"))
card.take()
try:
    for r in range(a.repeats):
        for n, img, env in (arms if r % 2 == 0 else arms[::-1]):
            print(f"=== {n}, repeat {r + 1}/{a.repeats}", flush=True)
            js = os.path.join(res_dir, f"{n}.r{r}.json")
            t = time.time()
            if not card.start(img, env):
                print(f"{n}: server did not start, see {n}.r{r}.log"); res = {"start": {"error": "server did not start"}}
            else:
                print(f"ready after {time.time() - t:.0f} s", flush=True)
                subprocess.run([sys.executable, os.path.join(B, "suite.py"), "--url", card.url(card.test) + "/v1", "--only", a.only, "--save", js])
                res = json.load(open(js)) if os.path.exists(js) else {"suite": {"error": "no result"}}
            with open(os.path.join(res_dir, f"{n}.r{r}.log"), "w") as lf: subprocess.run(["docker", "logs", card.test], stdout=lf, stderr=subprocess.STDOUT)
            json.dump(res, open(js, "w"), indent=1)
            runs[n].append(res)
finally:
    card.give()
tab = table(runs, names)
open(os.path.join(res_dir, "table.txt"), "w").write(open(os.path.join(res_dir, "arms.txt")).read() + "\n" + tab + "\n")
print("\n" + open(os.path.join(res_dir, "arms.txt")).read() + "\n" + tab + f"\n\nresults: {res_dir}")
