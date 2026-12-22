"""Inspect the include_static_vectors tok2vec graph shape + vectors on-disk
formats. Run: .venv/bin/python -I scratch/vectors/inspect_graph.py
"""
import importlib.metadata as im
assert im.version("thinc") == "10.0.0", im.version("thinc")
assert im.version("spacy") == "3.8.21", im.version("spacy")

import numpy as np
import srsly
from thinc.api import Model

import spacy
from spacy.lang.en import English
from spacy.ml.models.tok2vec import MultiHashEmbed
from spacy.vectors import Vectors
from spacy.vocab import Vocab

# --- 1. does thinc 10.0.0 have remap_ids? ---
import thinc.layers
print("thinc has remap_ids:", hasattr(thinc.layers, "remap_ids"))

# --- 2. build MultiHashEmbed with include_static_vectors ---
nlp = English()
vocab = nlp.vocab
rng = np.random.RandomState(42)
width, rows = 8, 32
words = ["apple", "apples", "banana", "bananas", "cat", "cats", "dog", "dogs",
         "zebra", "fruit", "animal", "run", "walk", "jump", "quick", "lazy"]
data = rng.uniform(-1.0, 1.0, (len(words), 4)).astype("float32")
vocab.vectors = Vectors(strings=vocab.strings, data=data, name="synthetic")
for i, w in enumerate(words):
    vocab.vectors.add(w, row=i)

model = MultiHashEmbed(
    width=width,
    attrs=["NORM", "PREFIX", "SUFFIX", "SHAPE"],
    rows=[16, 8, 8, 8],
    include_static_vectors=True,
)

# walk the node tree like thinc Model.walk
def walk(model, seen=None):
    seen = seen if seen is not None else set()
    if id(model) in seen:
        return
    seen.add(id(model))
    print("node:", model.name)
    print("  dims:", {k: model.has_dim(k) and model.get_dim(k) for k in model._dims})
    print("  attrs:", {k: repr(v)[:40] for k, v in model.attrs.items()})
    print("  params:", {k: (model.get_param(k).shape if model.has_param(k) else None) for k in model.param_names})
    for layer in model.layers:
        walk(layer, seen)

walk(model)

# initialize with docs so StaticVectors gets W (nO x nM=4)
from spacy.tokens import Doc
docs = [Doc(vocab, words=["apple", "zebra"], spaces=[True, False])]
model.initialize(X=docs)
print("after init:")
walk(model)

blob = model.to_bytes()
decoded = srsly.msgpack_loads(blob)
print("blob keys:", list(decoded.keys()))
nodes = decoded["nodes"]
print("root name:", nodes[0]["name"])
for i, n in enumerate(nodes):
    print(i, n["name"], "dims:", {k: v for k, v in n["dims"].items()})

# --- 3. forward output for parity fixture sanity ---
Y, _ = model(docs, is_train=False) if not isinstance(model.predict, property) else (None, None)
out = model.predict(docs)
print("predict type:", type(out), "len:", len(out))
print("out0 shape:", out[0].shape)

# --- 4. vectors serialization on a tiny table ---
v = Vectors(strings=vocab.strings, shape=(3, 2), name="t")
v.add(np.uint64(12345), vector=np.array([1.0, 2.0], dtype="float32"))
v.add(np.uint64(999), row=0)
import tempfile, os
d = tempfile.mkdtemp()
v.to_disk(d)
print("disk files:", sorted(os.listdir(d)))
cfg = srsly.read_json(os.path.join(d, "vectors.cfg"))
print("cfg:", cfg)
k2r = srsly.msgpack_loads(open(os.path.join(d, "key2row"), "rb").read())
print("key2raw loaded:", k2r)
raw = open(os.path.join(d, "key2row"), "rb").read()
print("key2row bytes:", raw.hex())
print("vectors npy bytes head:", open(os.path.join(d, "vectors"), "rb").read()[:80].hex())
