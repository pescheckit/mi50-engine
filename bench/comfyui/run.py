#!/usr/bin/env python3
"""Run a ComfyUI workflow and time it, optionally with the cards' power and clock while it runs.

    run.py WORKFLOW.json [--url http://127.0.0.1:8188] [--runs 3] [--warm 1] [--seed 42 | --new-seed]
           [--prefix bench/x] [--cards 6,7] [--json out.json]

WORKFLOW is the API format (ComfyUI's "Export (API)"), bare or as {"prompt": ...}. --warm runs first and is not
counted: the first run loads the models and compiles kernels. A fixed seed (the default keeps the workflow's own) gives
the same output in every run, so outputs of two arms can be compared with compare.py; --new-seed draws a new seed
per run. --cards samples power, clock and busy of those cards (sysfs card order, as rocm-smi numbers them) every
0.5 s and reports the medians over the busy samples.
"""
import argparse, glob, json, os, random, statistics, sys, threading, time, urllib.request


def call(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def card_dirs():
    """Device dirs of the AMD cards in PCI order, the order rocm-smi numbers them."""
    return sorted(os.path.dirname(os.path.dirname(h)) for h in glob.glob("/sys/bus/pci/drivers/amdgpu/0000:*/hwmon/hwmon*/name"))


def read(path, scale=1.0):
    try:
        return int(open(path).read().split()[0]) / scale
    except (OSError, ValueError, IndexError):
        return None


class Sampler(threading.Thread):
    def __init__(self, cards):
        super().__init__(daemon=True)
        dirs = card_dirs()
        self.cards = [(c, dirs[c], glob.glob(dirs[c] + "/hwmon/hwmon*")[0]) for c in cards]
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            for c, dev, hw in self.cards:
                watt = read(hw + "/power1_average", 1e6) or read(hw + "/power1_input", 1e6)
                mhz = read(hw + "/freq1_input", 1e6)
                busy = read(dev + "/gpu_busy_percent")
                self.samples.append((c, watt, mhz, busy))
            self.stop.wait(0.5)

    def summary(self):
        out = {}
        for c, _, _ in self.cards:
            s = [x for x in self.samples if x[0] == c and (x[3] or 0) > 50]
            if s:
                out[c] = {"watt": round(statistics.median(x[1] for x in s)),
                          "mhz": round(statistics.median(x[2] for x in s if x[2])) if any(x[2] for x in s) else None,
                          "busy_samples": len(s)}
        return out


def run_once(url, wf):
    t0 = time.time()
    pid = call(url, "/prompt", {"prompt": wf})["prompt_id"]
    while True:
        h = call(url, f"/history/{pid}")
        if pid in h and h[pid].get("status", {}).get("status_str") in ("success", "error"):
            break
        time.sleep(0.5)
    st = h[pid]["status"]
    errors = [m[1].get("exception_message", "")[:300] for m in st.get("messages", []) if m[0] == "execution_error"]
    files = [f.get("subfolder", "") + "/" + f["filename"] for o in h[pid]["outputs"].values()
             for k in ("images", "gifs", "videos", "audio") for f in o.get(k, [])]
    return round(time.time() - t0, 1), st["status_str"], errors, files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workflow")
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--new-seed", action="store_true")
    ap.add_argument("--prefix", help="filename_prefix for the Save nodes")
    ap.add_argument("--cards", help="cards to sample power and clock of, e.g. 6,7")
    ap.add_argument("--json", help="write the results here as well")
    a = ap.parse_args()

    wf = json.load(open(a.workflow))
    wf = wf.get("prompt", wf)

    def prepare():
        seed = random.randint(1, 2**31) if a.new_seed else a.seed
        for n in wf.values():
            i = n["inputs"]
            for k in ("seed", "noise_seed"):
                if seed is not None and k in i and not isinstance(i[k], list):
                    i[k] = seed
            if a.prefix and "filename_prefix" in i:
                i["filename_prefix"] = a.prefix
        return json.loads(json.dumps(wf))

    for w in range(a.warm):
        sec, st, err, _ = run_once(a.url, prepare())
        print(f"warm {w + 1}: {st} {sec} s", flush=True)
        for e in err:
            print("  ERROR", e)

    results = []
    for r in range(a.runs):
        sampler = Sampler([int(c) for c in a.cards.split(",")]) if a.cards else None
        if sampler:
            sampler.start()
        sec, st, err, files = run_once(a.url, prepare())
        power = {}
        if sampler:
            sampler.stop.set(); sampler.join(); power = sampler.summary()
        results.append({"run": r + 1, "status": st, "seconds": sec, "power": power, "files": files, "errors": err})
        pw = " ".join(f"card {c}: {p['watt']} W {p['mhz']} MHz" for c, p in power.items())
        print(f"run {r + 1}: {st} {sec} s {pw}".rstrip(), flush=True)
        for e in err:
            print("  ERROR", e)
        for f in files:
            print("  output", f)
    ok = [x["seconds"] for x in results if x["status"] == "success"]
    if len(ok) > 1:
        print(f"median {statistics.median(ok)} s over {len(ok)} runs (min {min(ok)}, max {max(ok)})")
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    sys.exit(0 if len(ok) == len(results) else 1)


if __name__ == "__main__":
    main()
