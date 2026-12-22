"""M1: dissect the en_core_web_trf transformer component blob.

Run with: .venv-trf/bin/python -I scratch/trf/dissect_package.py
(ground truth lives in the track-private venv .venv-trf; recreate with:
  uv venv .venv-trf --python .venv/bin/python
  uv pip install --python .venv-trf/bin/python torch==2.9.1 "spacy-curated-transformers==0.3.1" "curated-transformers==0.1.1" "curated-tokenizers==0.0.10" srsly thinc
  uv pip install --python .venv-trf/bin/python ./vendor/spaCy
  uv pip install --python .venv-trf/bin/python "https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl"
Prints:
  - thinc model graph of the `transformer` component
  - msgpack structure of transformer/model (blob)
  - shim state_dict keys/shapes/dtypes (torch.save zip)
  - byte_bpe_processor attr (vocab/merges) location + stats
  - strided-span + piece-encoding of a sample doc (sanity ground truth)
"""
import sys

SITE = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages"
sys.path.insert(0, SITE)

import io
import json
import zipfile
from pathlib import Path

import srsly
import spacy

assert spacy.__version__ == "3.8.21", f"version pin: {spacy.__version__}"
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1", md.version(
    "spacy-curated-transformers"
)
assert md.version("curated-transformers") == "0.1.1"

VENV = Path("/Users/sienna/Development/spacy-rs/.venv-trf")
MODEL = VENV / "lib/python3.12/site-packages/en_core_web_trf/en_core_web_trf-3.8.0"

blob = (MODEL / "transformer/model").read_bytes()
print(f"blob size: {len(blob)/1e6:.1f} MB")
msg = srsly.msgpack_loads(blob)
print("top-level msgpack keys:", list(msg.keys()))


def describe(obj, depth=0, path=""):
    pad = "  " * depth
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                print(f"{pad}{k}: {type(v).__name__} len={len(v)}")
                if depth < 3:
                    describe(v, depth + 1, path + "/" + str(k))
            elif isinstance(v, bytes):
                print(f"{pad}{k}: bytes len={len(v)} head={v[:16]!r}")
            else:
                print(f"{pad}{k}: {type(v).__name__} = {str(v)[:80]}")
    elif isinstance(obj, list):
        print(f"{pad}[{len(obj)} items]")
        if obj and depth < 3:
            describe(obj[0], depth + 1, path + "/0")


describe(msg)

# thinc Model blob: nodes/attrs/params/shims. Print every node's name/attrs;
# find the node with a shim and unpack the shim msgpack.
nodes = msg["nodes"]
attrs = msg["attrs"]
params = msg["params"]
shims = msg["shims"]
shim_bytes = None
for i, (node, node_attrs, node_params, node_shims) in enumerate(
    zip(nodes, attrs, params, shims)
):
    name = node.get("name") if isinstance(node, dict) else node
    print(f"\n== node {i}: {name}")
    if isinstance(node, dict):
        print("   dims:", node.get("dims"), "refs:", node.get("refs"))
    interesting = {
        k: (f"bytes[{len(v)}]" if isinstance(v, bytes) else v)
        for k, v in node_attrs.items()
    }
    print("   attrs:", json.dumps(interesting, default=str)[:400])
    print(
        "   params:",
        {k: (list(v.keys()) if isinstance(v, dict) else type(v).__name__) for k, v in node_params.items()}
        if node_params
        else {},
    )
    if node_shims:
        print("   SHIM:", type(node_shims).__name__)
        shims_flat = node_shims if isinstance(node_shims, list) else [node_shims]
        for shim in shims_flat:
            if isinstance(shim, dict):
                print("   shim keys:", list(shim.keys()))
                if "state" in shim:
                    shim_bytes = shim["state"]
            elif isinstance(shim, bytes):
                shim_msg = srsly.msgpack_loads(shim)
                print("   shim msg keys:", list(shim_msg.keys()))
                print("   shim config:", shim_msg.get("config"))
                shim_bytes = shim_msg["state"]
            else:
                print("   shim entry:", type(shim).__name__, str(shim)[:120])

assert shim_bytes is not None, "no shim state found"
print("\nshim bytes head:", shim_bytes[:8])

# torch.save zip container
zf = zipfile.ZipFile(io.BytesIO(shim_bytes))
names = zf.namelist()
print("\nzip entries (first 10):", names[:10])
pkl_name = [n for n in names if n.endswith("data.pkl")][0]

import pickletools  # just to confirm it's a normal pickle

raw = zf.read(pkl_name)
print(f"\n{pkl_name}: {len(raw)} bytes, starts {raw[:8]!r}")

import torch  # noqa: E402

sd = torch.load(io.BytesIO(shim_bytes), map_location="cpu", weights_only=True)
print(f"\nstate_dict: {len(sd)} tensors")
total = 0
for k, v in sd.items():
    total += v.numel()
    if not k.startswith("curated_encoder.layers.1"):
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
print(f"  total params: {total/1e6:.1f}M")

# Tokenizer attrs live in the thinc model attrs (piece_encoder subtree).
# Simpler: load the pipeline and introspect the live model.
nlp = spacy.load(MODEL)
trf = nlp.get_pipe("transformer")
print("\ncomponent:", type(trf).__name__, "listeners:", trf.listening_components)
m = trf.model
for node in m.walk():
    print(" node:", node.name, "dims:", node._dims)


def find_attr(model, attr):
    for node in model.walk():
        if attr in node.attrs:
            return node.attrs[attr], node.name
    return None, None


bbp, owner = find_attr(m, "byte_bpe_processor")
print("\nbyte_bpe_processor on node:", owner)
print(" vocab entries:", len(bbp.vocab))
print(" merges:", len(bbp.merges), "first 5:", bbp.merges[:5])
print(" unk/bos/eos ids:", bbp.piece_id("<unk>"), bbp.piece_id("<s>"), bbp.piece_id("</s>"))
ids = [bbp.encode_as_ids(" Hello"), bbp.encode_as_ids("don't"), bbp.encode_as_ids("ʹn't")]
toks = [bbp.encode_as_pieces(t) for t in [" Hello", "don't", " ʹn't"]]
print(" encode ' Hello':", ids[0], toks[0])
print(" encode \"don't\":", ids[1], toks[1])
print(" encode \"ʹn't\":", ids[2], toks[2])

# strided spans + pieces for a sample text
doc = nlp.make_doc("Hello world! This is a transformer test, don't you think?")
pieces_node = [n for n in m.walk() if n.name == "byte_bpe_encoder"][0]
piece_ragged, _ = pieces_node([doc], is_train=False)
print("\npiece ids:", piece_ragged[0].dataXd.tolist())
print("lengths:", piece_ragged[0].lengths.tolist())
print(
    "token texts:", [t.text for t in doc], "is_space:", [t.is_space for t in doc]
)
