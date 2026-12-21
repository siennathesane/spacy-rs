"""Generate real en_core_web_sm fixtures: senter/tagger/tok2vec/parser I/O.

Run: .venv/bin/python -I scratch/nn/gen_fixtures_real.py

Copies the small real model blobs (senter 197KB, tagger 19KB, parser 320KB)
into fixtures; the 6MB tok2vec blob is NOT copied (the Rust test loads it from
the venv path and skips if absent, but its I/O fixtures are committed).
"""
import json
import os
import shutil

import numpy as np
import srsly

FIX = "/Users/sienna/Development/spacy-rs/crates/spacy-nn/tests/fixtures"
DATA = os.path.join(FIX, "data")
MODEL_DIR = (
    "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/"
    "en_core_web_sm/en_core_web_sm-3.8.0"
)
os.makedirs(DATA, exist_ok=True)

import spacy  # noqa: E402
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "I like turtles, and Server2008 usernames!",
]

nlp = spacy.load("en_core_web_sm")
docs = list(nlp.pipe(TEXTS))

# tok2vec sets doc.tensor for every doc in the pipeline run.
print("tok2vec tensor shape:", docs[0].tensor.shape, docs[0].tensor.dtype)


def save_io(name, arrays, meta):
    np.savez(os.path.join(DATA, name + ".npz"), **arrays)
    with open(os.path.join(DATA, name + ".json"), "w") as f:
        json.dump(meta, f, indent=1)


# ---------------------------------------------------------------------------
# tok2vec: feature ids in, doc tensors out (blob itself stays in the venv)
# ---------------------------------------------------------------------------
tok2vec_model = nlp.get_pipe("tok2vec").model
columns = None
for node in tok2vec_model.walk():
    if node.name == "extract_features":
        columns = list(node.attrs["columns"])
print("tok2vec columns:", columns)

arrays = {}
meta = {"texts": TEXTS, "columns": columns, "doc_lengths": [len(d) for d in docs]}
for i, doc in enumerate(docs):
    feats = doc.to_array(columns).astype("uint64")
    arrays[f"in{i}_shape"] = np.array(feats.shape)
    arrays[f"in{i}_data"] = feats.ravel()
    tensors = np.asarray(doc.tensor, dtype="float32")
    arrays[f"out{i}_shape"] = np.array(tensors.shape)
    arrays[f"out{i}_data"] = tensors.ravel()
save_io("real_tok2vec_io", arrays, meta)
print("tok2vec io saved")

# ---------------------------------------------------------------------------
# senter: real blob + real end-to-end forward (ids -> logits)
# ---------------------------------------------------------------------------
shutil.copyfile(os.path.join(MODEL_DIR, "senter/model"), os.path.join(FIX, "real_senter.bin"))
senter_model = nlp.get_pipe("senter").model
senter_cols = None
for node in senter_model.walk():
    if node.name == "extract_features":
        senter_cols = list(node.attrs["columns"])
print("senter columns:", senter_cols)
senter_outs = senter_model.predict(docs)
arrays = {}
meta = {"texts": TEXTS, "columns": senter_cols, "doc_lengths": [len(d) for d in docs]}
for i, (doc, y) in enumerate(zip(docs, senter_outs)):
    feats = doc.to_array(senter_cols).astype("uint64")
    arrays[f"in{i}_shape"] = np.array(feats.shape)
    arrays[f"in{i}_data"] = feats.ravel()
    y = np.asarray(y, dtype="float32")
    arrays[f"out{i}_shape"] = np.array(y.shape)
    arrays[f"out{i}_data"] = y.ravel()
save_io("real_senter_io", arrays, meta)
print("senter saved; out shape:", np.asarray(senter_outs[0]).shape)

# ---------------------------------------------------------------------------
# tagger: real blob; input = doc.tensor (tok2vec output), output = logits
# ---------------------------------------------------------------------------
shutil.copyfile(os.path.join(MODEL_DIR, "tagger/model"), os.path.join(FIX, "real_tagger.bin"))
tagger_model = nlp.get_pipe("tagger").model
softmax_node = None
for node in tagger_model.walk():
    if node.name == "softmax":
        softmax_node = node
print("tagger softmax attrs:", softmax_node.attrs.get("softmax_normalize"), softmax_node.attrs.get("softmax_temperature"))
arrays = {}
meta = {"doc_lengths": [len(d) for d in docs], "n_labels": len(nlp.get_pipe("tagger").labels)}
for i, doc in enumerate(docs):
    tokvecs = np.asarray(doc.tensor, dtype="float32")
    logits = softmax_node.predict(tokvecs)
    arrays[f"in{i}_shape"] = np.array(tokvecs.shape)
    arrays[f"in{i}_data"] = tokvecs.ravel()
    logits = np.asarray(logits, dtype="float32")
    arrays[f"out{i}_shape"] = np.array(logits.shape)
    arrays[f"out{i}_data"] = logits.ravel()
save_io("real_tagger_io", arrays, meta)
print("tagger saved; logits shape:", np.asarray(logits).shape)

# ---------------------------------------------------------------------------
# parser: real blob; synthetic state ids over real tokvecs -> hiddens + scores
# ---------------------------------------------------------------------------
shutil.copyfile(os.path.join(MODEL_DIR, "parser/model"), os.path.join(FIX, "real_parser.bin"))
parser_model = nlp.get_pipe("parser").model
# BFS walk: [0] root, [1] tok2vec chain, [2] precomputable_affine, [3] upper linear
nodes = list(parser_model.walk())
pa_node = nodes[2]
upper_node = nodes[3]
assert pa_node.name == "precomputable_affine", pa_node.name
assert upper_node.name == "linear", upper_node.name
nF = pa_node.get_dim("nF")
nO = pa_node.get_dim("nO")
nP = pa_node.get_dim("nP")
print(f"parser lower: nF={nF} nO={nO} nP={nP}")

# real tokvecs for the first doc: the parser's tok2vec chain is
# [listener (doc.tensor), list2array, linear(64, 96)] -> 64-dim tokvecs
tokvecs64_node = None
for node in nodes[1].walk():
    if node.name == "linear" and node.get_dim("nO") == 64:
        tokvecs64_node = node
assert tokvecs64_node is not None
tokvecs = np.asarray(tokvecs64_node.predict(np.asarray(docs[0].tensor, dtype="float32")))
# cached = precomputable_affine.predict(tokvecs) -> (nB+1, nF, nO, nP)
cached = np.asarray(pa_node.predict(tokvecs))
print("cached shape:", cached.shape)

rng = np.random.default_rng(7)
n_states = 5
ids = rng.integers(0, len(tokvecs), size=(n_states, nF))
ids[0, 2] = -1
ids[3, :] = -1
ids[4, 5] = -1
ids = ids.astype("int32")

# parser_model.pyx sum_state_features + bias + maxout
vec = np.zeros((n_states, nO * nP), dtype="float32")
for b in range(n_states):
    for f in range(nF):
        row = cached[0, f] if ids[b, f] < 0 else cached[ids[b, f] + 1, f]
        vec[b] += row.ravel()
vec += np.asarray(pa_node.get_param("b"), dtype="float32").ravel()
if nP >= 2:
    cand = vec.reshape((n_states, nO, nP))
    hiddens = cand.max(axis=2).astype("float32")
else:
    hiddens = vec.astype("float32")
scores = np.asarray(upper_node.predict(hiddens), dtype="float32")

arrays = {
    "tokvecs_shape": np.array(tokvecs.shape),
    "tokvecs_data": tokvecs.ravel(),
    "ids_shape": np.array(ids.shape),
    "ids_data": ids.astype("int64").ravel(),
    "hiddens_shape": np.array(hiddens.shape),
    "hiddens_data": hiddens.ravel(),
    "scores_shape": np.array(scores.shape),
    "scores_data": scores.ravel(),
}
meta = {"nF": int(nF), "nO": int(nO), "nP": int(nP), "n_states": n_states,
        "doc_length": int(len(docs[0]))}
save_io("real_parser_io", arrays, meta)
print("parser saved; scores shape:", scores.shape)

print("real fixtures done")
