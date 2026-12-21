"""Inspect parser + tagger + senter params/attrs in detail."""
import numpy as np
import srsly

base = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"

for comp in ["parser", "tagger", "senter"]:
    msg = srsly.msgpack_loads(open(f"{base}/{comp}/model", "rb").read())
    print(f"===== {comp}")
    for i, (node, attrs, params) in enumerate(zip(msg["nodes"], msg["attrs"], msg["params"])):
        dec = {k: srsly.msgpack_loads(v) for k, v in attrs.items()}
        ps = {k: (v.shape, str(v.dtype)) if isinstance(v, np.ndarray) else v for k, v in params.items()}
        print(f"[{i}] {node['name'][:70]!r} dims={node['dims']} refs={node['refs']} attrs={dec} params={ps}")
