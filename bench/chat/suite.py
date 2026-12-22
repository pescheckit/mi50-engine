#!/usr/bin/env python3
"""seeds.py and then code.py (SUITE="prefill.py seeds.py code.py" for others) against one server, for ab.sh:
BENCH=suite.py bench/chat/ab.sh ... (extra args go to each)."""
import os, subprocess, sys
d = os.path.dirname(os.path.abspath(__file__))
for s in os.environ.get("SUITE", "seeds.py code.py").split():
    print(f"--- {s}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(d, s)] + sys.argv[1:])
    if r.returncode: sys.exit(r.returncode)
