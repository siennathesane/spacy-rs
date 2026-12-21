"""Dump full tok2vec node tree with decoded attrs and param shapes."""
import numpy as np
import srsly

base = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
msg = srsly.msgpack_loads(open(base + "/tok2vec/model", "rb").read())

for i, (node, attrs, params, shims) in enumerate(
    zip(msg["nodes"], msg["attrs"], msg["params"], msg["shims"])
):
    dec_attrs = {k: srsly.msgpack_loads(v) for k, v in attrs.items()}
    pshapes = {
        k: (v.shape, str(v.dtype)) if isinstance(v, np.ndarray) else v
        for k, v in params.items()
    }
    print(f"[{i}] name={node['name'][:90]!r}")
    print(f"     dims={node['dims']} refs={node['refs']}")
    if dec_attrs:
        print(f"     attrs={dec_attrs}")
    if pshapes:
        print(f"     params={pshapes}")
    if shims:
        print(f"     shims={[len(s) for s in shims]}")

print("\n=== top-level config.cfg ===")
print(open(base + "/config.cfg").read()[:3500])
