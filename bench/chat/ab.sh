#!/bin/bash
# A/B of Ruby images or settings on one card, with the card's production setup: see ab.py, which this runs.
# bench/chat/ab.sh "name=image VAR=x ..." ...  (or the old "name|image|-e VAR=x" form), on CARD (default 7)
exec python3 "$(cd "$(dirname "$0")" && pwd)/ab.py" --card "${CARD:-7}" "$@"
