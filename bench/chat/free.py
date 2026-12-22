#!/usr/bin/env python3
"""Exit 0 when nobody uses a card, waiting up to 20 minutes. free.py CARD
Asks STATUS_URL ({"cards": [{"name": ..., "busy": ...}]}) for the container named SERVING ({n} = CARD); without
STATUS_URL there is nothing to wait for."""
import json, os, sys, time, urllib.request
url, name = os.environ.get("STATUS_URL"), os.environ.get("SERVING", "").replace("{n}", sys.argv[1])
if not url or not name:
    sys.exit(0)
for _ in range(240):
    cards = json.load(urllib.request.urlopen(url, timeout=10))["cards"]
    if not any(c["name"] == name and c["busy"] for c in cards):
        sys.exit(0)
    time.sleep(5)
sys.exit(f"{name} stays busy")
