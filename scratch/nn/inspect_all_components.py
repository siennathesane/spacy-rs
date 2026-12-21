"""Enumerate all layer node names across every sm component model blob."""
import numpy as np
import srsly

base = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
import os

for comp in sorted(os.listdir(base)):
    p = os.path.join(base, comp, "model")
    if not os.path.isfile(p):
        continue
    raw = open(p, "rb").read()
    try:
        msg = srsly.msgpack_loads(raw)
    except Exception as e:
        print(f"{comp}: NOT THINC BLOB ({e})")
        continue
    names = [n["name"] for n in msg["nodes"]]
    print(f"=== {comp} ({len(raw)} bytes, {len(names)} nodes)")
    for n in names:
        print("   ", n[:160])
