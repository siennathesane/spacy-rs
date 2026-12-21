"""Inspect srsly msgpack numpy encoding + real en_core_web_sm model blobs."""
import srsly
import numpy as np

# 1. Raw wire format of a small array
arr = np.arange(6, dtype=np.float32).reshape(2, 3)
blob = srsly.msgpack_dumps({"a": arr, "none": None, "s": "x"})
print("wire bytes:", blob.hex())
print("wire repr:", blob)

# 2. Real sm tagger model
import struct

path = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0/tagger/model"
raw = open(path, "rb").read()
print("\ntagger/model size:", len(raw), "first bytes:", raw[:8].hex())

msg = srsly.msgpack_loads(raw)

def describe(obj, depth=0, max_children=6, key="", max_depth=6):
    pad = "  " * depth
    t = type(obj).__name__
    if isinstance(obj, np.ndarray):
        print(f"{pad}{key}: ndarray shape={obj.shape} dtype={obj.dtype}")
    elif isinstance(obj, dict):
        print(f"{pad}{key}: dict({len(obj)}) keys={list(obj.keys())[:8]}")
        if depth < max_depth:
            for k, v in list(obj.items())[:max_children]:
                describe(v, depth + 1, max_children, repr(k)[:30], max_depth)
            if len(obj) > max_children:
                print(f"{pad}  ... {len(obj)-max_children} more")
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{key}: {t}({len(obj)})")
        if depth < max_depth:
            for i, v in enumerate(obj[:max_children]):
                describe(v, depth + 1, max_children, f"[{i}]", max_depth)
            if len(obj) > max_children:
                print(f"{pad}  ... {len(obj)-max_children} more")
    elif isinstance(obj, bytes):
        print(f"{pad}{key}: bytes({len(obj)}) head={obj[:24]!r}")
    else:
        print(f"{pad}{key}: {t} = {obj!r}"[:200])

describe(msg, key="tagger_model", max_depth=4)
