"""Generate differential-test fixtures for spacy-nn.

Run: .venv/bin/python -I scratch/nn/gen_fixtures.py
Outputs into crates/spacy-nn/tests/fixtures/ (raw model bytes) and
crates/spacy-nn/tests/fixtures/data/ (npz I/O pairs + json metadata).

All synthetic models use deterministic weights (numpy RandomState seeds).
"""
import json
import os
import struct

import numpy as np
import srsly

FIX = "/Users/sienna/Development/spacy-rs/crates/spacy-nn/tests/fixtures"
DATA = os.path.join(FIX, "data")
os.makedirs(DATA, exist_ok=True)

from thinc.api import (  # noqa: E402
import importlib.metadata as _im  # noqa: E402assert _im.version("thinc") == "10.0.0", (    f"ground-truth thinc must be the pinned 10.0.0, got {_im.version('thinc')}")    HashEmbed,
    LayerNorm,
    Linear,
    Maxout,
    Softmax,
    chain,
    clone,
    concatenate,
    expand_window,
    list2array,
    list2ragged,
    ragged2list,
    residual,
    with_array,
)
from thinc.backends.numpy_ops import NumpyOps  # noqa: E402

OPS = NumpyOps()


def save_io(name, arrays: dict, meta: dict | None = None):
    """Save I/O arrays to an npz and meta to json."""
    np.savez(os.path.join(DATA, name + ".npz"), **arrays)
    if meta is not None:
        with open(os.path.join(DATA, name + ".json"), "w") as f:
            json.dump(meta, f, indent=1)


# ---------------------------------------------------------------------------
# 1. Hash vectors: ground truth for numpy_ops.hash (MurmurHash3_x86_128_uint64)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
ids = np.concatenate(
    [
        np.arange(0, 16, dtype=np.uint64),
        np.array([2**32, 2**63, 2**64 - 1, 10**12, 999999], dtype=np.uint64),
        rng.integers(0, 2**64, size=32, dtype=np.uint64),
    ]
)
seeds = [8, 9, 10, 11, 12, 13]
rows = []
for seed in seeds:
    keys = OPS.hash(ids, seed)  # (n, 4) uint32
    for i in range(len(ids)):
        rows.append({"id": int(ids[i]), "seed": seed, "keys": [int(k) for k in keys[i]]})
with open(os.path.join(DATA, "hash_vectors.json"), "w") as f:
    json.dump({"vectors": rows}, f)
print(f"hash_vectors: {len(rows)} vectors")


def randomize_params(model, seed):
    """Deterministically initialize every param in BFS order."""
    rs = np.random.RandomState(seed)
    for node in model.walk():
        for pname in node.param_names:
            if node.has_param(pname):
                shape = tuple(node.get_param(pname).shape)
                # shapes are only known after init; initialize first with zeros
                node.set_param(pname, np.zeros(shape, dtype="f"))
    # do a proper init with random values
    for node in model.walk():
        for pname in node.param_names:
            if node.has_param(pname):
                pass
    return model


def fill_random(model, seed):
    rs = np.random.RandomState(seed)
    for node in model.walk():
        for pname in node.param_names:
            if node.has_param(pname) and node.get_param(pname) is not None:
                arr = node.get_param(pname)
                new = rs.uniform(-0.5, 0.5, size=arr.shape).astype("float32")
                node.set_param(pname, new)
            elif node.has_param(pname):
                # uninitialized: layernorm G defaults? set via dims
                pass


def init_model(model, X=None, Y=None):
    model.initialize(X, Y)
    return model


def dump_model_io(name, model, inputs, seed=0):
    """Serialize model, run predictions, save bytes + I/O npz.

    Inputs/outputs may be arrays or lists of arrays (list-of-docs models);
    each doc is stored as in{i}_d{j}/out{i}_d{j} with shapes in meta json.
    """
    blob = model.to_bytes()
    with open(os.path.join(FIX, name + ".bin"), "wb") as f:
        f.write(blob)
    outputs = []
    for x in inputs:
        y = model.predict(x)
        outputs.append(y)
    arrays = {}
    meta = {"inputs": [], "outputs": []}
    for i, (x, y) in enumerate(zip(inputs, outputs)):

        def store(prefix, obj):
            if isinstance(obj, (list, tuple)):
                meta_entry = []
                for j, arr in enumerate(obj):
                    arr = np.asarray(arr)
                    arrays[f"{prefix}_d{j}_shape"] = np.array(arr.shape)
                    arrays[f"{prefix}_d{j}_data"] = arr.ravel()
                    meta_entry.append(list(arr.shape))
                return {"docs": meta_entry}
            arr = np.asarray(obj)
            arrays[f"{prefix}_shape"] = np.array(arr.shape)
            arrays[f"{prefix}_data"] = arr.ravel()
            return {"single": list(arr.shape)}

        meta["inputs"].append(store(f"in{i}", x))
        meta["outputs"].append(store(f"out{i}", y))
    save_io(name + "_io", arrays, meta)
    print(f"{name}: {len(blob)} bytes, {len(inputs)} inputs")


# ---------------------------------------------------------------------------
# 2. Linear -> Softmax (normalize=True and normalize=False variants)
# ---------------------------------------------------------------------------
lin = Linear(5, 3)
model_ls = chain(lin, Softmax(4, 5))
model_ls.initialize(X=np.zeros((2, 3), dtype="f"), Y=np.zeros((2, 4), dtype="f"))
fill_random(model_ls, 101)
inputs = [
    np.array([[1.0, -2.0, 3.0], [0.5, 0.25, -0.75]], dtype="f"),
    np.array([[10.0, 0.0, -10.0]], dtype="f"),
]
dump_model_io("synth_linear_softmax", model_ls, inputs, 101)

# unnormalized (tagger-style)
model_lsu = chain(Linear(5, 3), Softmax(4, 5))
model_lsu.initialize(X=np.zeros((2, 3), dtype="f"), Y=np.zeros((2, 4), dtype="f"))
softmax_node = model_lsu.get_ref("softmax") if model_lsu.has_ref("softmax") else None
for node in model_lsu.walk():
    if node.name == "softmax":
        node.attrs["softmax_normalize"] = False
        node.attrs["softmax_temperature"] = 1.0
fill_random(model_lsu, 102)
dump_model_io("synth_linear_softmax_unnorm", model_lsu, inputs, 102)

# temperature variant
model_lst = chain(Linear(5, 3), Softmax(4, 5))
model_lst.initialize(X=np.zeros((2, 3), dtype="f"), Y=np.zeros((2, 4), dtype="f"))
for node in model_lst.walk():
    if node.name == "softmax":
        node.attrs["softmax_normalize"] = True
        node.attrs["softmax_temperature"] = 2.5
fill_random(model_lst, 103)
dump_model_io("synth_linear_softmax_temp", model_lst, inputs, 103)

# ---------------------------------------------------------------------------
# 3. Maxout(nP=3) -> LayerNorm (the sm tok2vec head)
# ---------------------------------------------------------------------------
mo = Maxout(4, 6, nP=3)
model_ml = chain(mo, LayerNorm(nI=4))
model_ml.initialize(X=np.zeros((2, 6), dtype="f"), Y=np.zeros((2, 4), dtype="f"))
fill_random(model_ml, 201)
inputs_ml = [
    np.array([[1.0, -2.0, 3.0, -4.0, 5.0, -6.0], [0.5, 0.25, -0.75, 2.0, -1.0, 0.0]], dtype="f"),
    np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], dtype="f"),
]
dump_model_io("synth_maxout_layernorm", model_ml, inputs_ml, 201)

# ---------------------------------------------------------------------------
# 4. Multi-attr embed stack: list2ragged >> with_array(concat(hashembed x3))
#    >> with_array(maxout >> layernorm) >> ragged2list
#    (spaCy MultiHashEmbed.v2 minus extract_features)
# ---------------------------------------------------------------------------
width = 8
attrs = ["NORM", "PREFIX", "SUFFIX"]
rowsizes = [50, 30, 30]
embeds = [
    HashEmbed(width, rowsizes[i], column=i, seed=8 + i, dropout=0.0)
    for i in range(len(attrs))
]
model_emb = chain(
    list2ragged(),
    with_array(concatenate(*embeds)),
    with_array(chain(Maxout(width, width * 3, nP=3), LayerNorm(nI=width))),
    ragged2list(),
)
int_inputs = [
    np.array([[7, 101, 55], [13, 202, 66], [99, 7, 77]], dtype="uint64"),
    np.array([[5, 55, 5]], dtype="uint64"),
]
model_emb.initialize(X=int_inputs, Y=None)
fill_random(model_emb, 301)
dump_model_io("synth_embed_stack", model_emb, [int_inputs], 301)

# ---------------------------------------------------------------------------
# 5. Encoder: with_array(pad=2)( clone(residual(expand_window(1) >> Maxout >>
#    LayerNorm), depth=2) )  -- sm MaxoutWindowEncoder minus dropout
# ---------------------------------------------------------------------------
width2 = 4
cnn = chain(expand_window(window_size=1), Maxout(width2, width2 * 3, nP=3), LayerNorm(nI=width2))
enc_inner = clone(residual(cnn), 2)
model_enc = with_array(enc_inner, pad=2)
float_inputs = [
    np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 5.0, 0.0, 2.0], [3.0, 3.0, 3.0, 3.0]], dtype="f"),
    np.array([[0.5, -0.5, 1.5, -1.5], [2.0, 2.0, 2.0, 2.0], [0.0, 1.0, -1.0, 0.5], [9.0, 8.0, 7.0, 6.0]], dtype="f"),
]
model_enc.initialize(X=float_inputs, Y=None)
fill_random(model_enc, 401)
dump_model_io("synth_encoder_pad", model_enc, [float_inputs], 401)

# ---------------------------------------------------------------------------
# 6. list2array >> linear (parser lower shape)
# ---------------------------------------------------------------------------
model_l2a = chain(list2array(), Linear(6, 4))
model_l2a.initialize(X=float_inputs, Y=None)
fill_random(model_l2a, 501)
dump_model_io("synth_list2array_linear", model_l2a, [float_inputs], 501)

print("synthetic fixtures done")
