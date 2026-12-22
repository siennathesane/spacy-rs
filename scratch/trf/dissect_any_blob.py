"""Dissect ANY installed trf wheel's transformer blob: node graph,
piece-encoder family + adapter chain, strided-spans attrs, root nO,
config architecture + model geometry, state-dict inventory summary.

  OMP_NUM_THREADS=1 .venv-trf/bin/python -I scratch/trf/dissect_any_blob.py \
      .venv-trf/lib/python3.12/site-packages/<model>/<model>-<ver>
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import srsly

model_dir = Path(sys.argv[1])
blob = (model_dir / "transformer" / "model").read_bytes()
cfg_text = (model_dir / "config.cfg").read_text()

# --- config: transformer section facts -------------------------------------
arch = None
geo = {}
in_model = False
for line in cfg_text.splitlines():
    if line.startswith("[components.transformer.model"):
        in_model = "with_spans" not in line and "grad_scaler" not in line
        continue
    if line.startswith("["):
        in_model = False
        continue
    if in_model and "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"')
        if k == "@architectures":
            arch = v
        elif k in (
            "vocab_size", "hidden_width", "intermediate_width",
            "num_attention_heads", "num_hidden_layers",
            "max_position_embeddings", "model_max_length",
            "padding_idx", "type_vocab_size", "layer_norm_eps", "hidden_act",
        ):
            geo[k] = v
spans = {}
in_spans = False
for line in cfg_text.splitlines():
    if line.startswith("[components.transformer.model.with_spans"):
        in_spans = True
        continue
    if line.startswith("["):
        in_spans = False
        continue
    if in_spans and "=" in line:
        k, v = line.split("=", 1)
        if k.strip() != "@architectures":
            spans[k.strip()] = v.strip()

print(f"model_dir: {model_dir}")
print(f"architecture: {arch}")
print(f"geometry: {geo}")
print(f"with_spans: {spans}")

# --- blob node graph --------------------------------------------------------
root = srsly.msgpack_loads(blob)
nodes = root["nodes"]
print(f"\nblob top keys: {list(root.keys())}  nodes={len(nodes)}")
adapter = "none"
piece_enc = None
for i, (n, a, sh) in enumerate(zip(nodes, root["attrs"], root["shims"])):
    name = n["name"] if isinstance(n, dict) and "name" in n else n
    akeys = sorted(a.keys()) if isinstance(a, dict) else None
    dims = n.get("dims") if isinstance(n, dict) else None
    refs = n.get("refs") if isinstance(n, dict) else None
    print(f"  [{i}] {name!r} attrs={akeys} dims={dims} refs={refs}")
    if name == "pytorch" and isinstance(sh, list) and sh:
        shim = srsly.msgpack_loads(bytes(sh[0]))
        sd = shim.get("state")
        print(f"       shim keys={sorted(shim.keys())} state_bytes={len(sd) if sd else 0}")
    if name and ("adapter" in str(name)):
        adapter = name
    if name in (
        "byte_bpe_encoder", "sentencepiece_encoder", "wordpiece_encoder",
    ):
        piece_enc = name
        for k, v in sorted(a.items()):
            if isinstance(v, (bytes, bytearray)):
                print(f"       attr {k}: bytes[{len(v)}]")
                try:
                    inner = srsly.msgpack_loads(bytes(v))
                    print(f"         msgpack -> {type(inner).__name__}: "
                          f"{str(inner)[:120]}")
                except Exception:
                    pass
            else:
                print(f"       attr {k}: {v}")

print(f"\nPIECE_ENCODER: {piece_enc}  ADAPTER: {adapter}")
