"""Inspect tok2vec component model blob + config."""
import numpy as np
import srsly

base = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
raw = open(base + "/tok2vec/model", "rb").read()
print("tok2vec/model size:", len(raw), "first bytes:", raw[:8].hex())
msg = srsly.msgpack_loads(raw)


def describe(obj, depth=0, max_children=8, key="", max_depth=8):
    pad = "  " * depth
    t = type(obj).__name__
    if isinstance(obj, np.ndarray):
        print(f"{pad}{key}: ndarray shape={obj.shape} dtype={obj.dtype} sum={float(obj.sum()):.4f}")
    elif isinstance(obj, dict):
        print(f"{pad}{key}: dict({len(obj)}) keys={list(obj.keys())[:10]}")
        if depth < max_depth:
            for k, v in list(obj.items())[:max_children]:
                describe(v, depth + 1, max_children, repr(k)[:40], max_depth)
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
        print(f"{pad}{key}: bytes({len(obj)}) head={obj[:48]!r}")
    else:
        print(f"{pad}{key}: {t} = {obj!r}"[:250])


describe(msg, key="tok2vec_model", max_depth=10)

print("\n=== tok2vec config.cfg ===")
print(open(base + "/tok2vec/cfg", "rb").read().decode())
print("=== tagger cfg ===")
print(open(base + "/tagger/cfg", "rb").read().decode())
