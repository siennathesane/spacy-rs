"""Generate differential-test fixtures for the vectors port (spacy-vectors,
spacy-core vector accessors, spacy-nn StaticVectors).

Run: .venv/bin/python -I scratch/vectors/gen_fixtures.py
Outputs:
- crates/spacy-vectors/tests/fixtures/synthetic_vectors/  (model-style vocab
  dir: vectors npy + key2row msgpack + vectors.cfg)
- crates/spacy-vectors/tests/fixtures/synthetic_vectors_keys/ (v2-legacy
  layout with a row-aligned keys npy, for the load_keys path)
- crates/spacy-vectors/tests/fixtures/vectors_fixtures.json (lookups, doc
  vector/similarity semantics, lexeme ranks, most_similar results)
- crates/spacy-vectors/tests/fixtures/md_probe.json  (small en_core_web_md
  sample for the SPACY_MD_MODEL_DIR-gated test; requires the model)
- crates/spacy-nn/tests/fixtures/staticvectors_mhe.bin (serialized
  MultiHashEmbed include_static_vectors graph, deterministic params)
- crates/spacy-nn/tests/fixtures/data/staticvectors_io.npz + .json
  (per-doc feature matrices, vectors table + key2row, expected outputs)

All tables/weights use seeded numpy RandomState; nothing depends on
glorot-init randomness.
"""
import importlib.metadata as im

assert im.version("spacy") == "3.8.21", im.version("spacy")
assert im.version("thinc") == "10.0.0", im.version("thinc")

import json
import os
import shutil

import numpy as np
import srsly
from thinc.api import Model

import spacy
from spacy.lang.en import English
from spacy.ml.models.tok2vec import MultiHashEmbed
from spacy.tokens import Doc
from spacy.vectors import Vectors
from spacy.vocab import Vocab

ROOT = "/Users/sienna/Development/spaCy-rs"
VEC_FIX = os.path.join(ROOT, "crates/spacy-vectors/tests/fixtures")
NN_FIX = os.path.join(ROOT, "crates/spacy-nn/tests/fixtures")
NN_DATA = os.path.join(NN_FIX, "data")
os.makedirs(NN_DATA, exist_ok=True)

ROWS, DIMS = 100, 8

# ---------------------------------------------------------------------------
# 1. Synthetic table + vocab
# ---------------------------------------------------------------------------
rng = np.random.RandomState(2024)
data = rng.uniform(-1.0, 1.0, (ROWS, DIMS)).astype("float32")

nlp = English()
vocab = nlp.vocab
# 98 keyed words; rows 98/99 stay keyless (unset rows for is_full).
words = [f"wv{i:03d}" for i in range(ROWS - 2)]
aliases = [f"alias{i:02d}" for i in range(20)]
# 20 alias keys sharing rows; rows 98/99 stay keyless (unset rows).
alias_rows = [(i * 4) % 98 for i in range(20)]

vecs = Vectors(strings=vocab.strings, shape=(ROWS, DIMS), name="synthetic")
word_hash, alias_hash = {}, {}
for i, w in enumerate(words):
    h = vocab.strings.add(w)
    word_hash[w] = h
    vecs.add(h, vector=data[i], row=i)
for j, a in enumerate(aliases):
    h = vocab.strings.add(a)
    alias_hash[a] = h
    vecs.add(h, row=alias_rows[j])
vocab.vectors = vecs

oov_words = ["oov0", "oov1", "oov2", "oov3"]
for w in oov_words:
    vocab.strings.add(w)
oov_hash = {w: vocab.strings[w] for w in oov_words}

assert vecs.n_keys == len(words) + len(aliases)
assert not vecs.is_full  # rows 98/99 unset


def save_dir(path, vectors_obj):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)
    vectors_obj.to_disk(path, exclude=["strings"])


syn_dir = os.path.join(VEC_FIX, "synthetic_vectors")
save_dir(syn_dir, vecs)

# v2-legacy layout: vectors + row-aligned keys npy, no key2row.
keys_dir = os.path.join(VEC_FIX, "synthetic_vectors_keys")
if os.path.exists(keys_dir):
    shutil.rmtree(keys_dir)
os.makedirs(keys_dir)
small = rng.uniform(-1.0, 1.0, (5, 4)).astype("float32")
kv = Vectors(strings=vocab.strings, data=small, name="legacy")
legacy_words = ["wv000", "wv001", "wv002", "wv003", "wv004"]
legacy_keys = np.array([vocab.strings[w] for w in legacy_words], dtype="uint64")
kv = Vectors(strings=vocab.strings, data=small, keys=legacy_keys, name="legacy")
# numpy.save appends .npy when given a path without one; spaCy writes to
# open file objects, so use file handles to get the extensionless names.
with open(os.path.join(keys_dir, "vectors"), "wb") as f:
    np.save(f, small, allow_pickle=False)
with open(os.path.join(keys_dir, "keys"), "wb") as f:
    np.save(f, legacy_keys, allow_pickle=False)
srsly.write_json(os.path.join(keys_dir, "vectors.cfg"), {"mode": "default"})

# ---------------------------------------------------------------------------
# 2. Vectors-level fixtures: lookups, get_batch, most_similar
# ---------------------------------------------------------------------------
lookups = []
for i, w in enumerate(words):
    h = word_hash[w]
    lookups.append(
        {
            "word": w,
            "hash": int(h),
            "row": i,
            "vector": data[i].tolist(),
        }
    )
for j, a in enumerate(aliases):
    lookups.append(
        {
            "word": a,
            "hash": int(alias_hash[a]),
            "row": alias_rows[j],
            "vector": data[alias_rows[j]].tolist(),
        }
    )

# get_batch incl. the OOV wrap quirk (missing key -> last row 99).
batch_keys = [
    word_hash["wv000"],
    oov_hash["oov0"],
    alias_hash["alias03"],
    word_hash["wv099" if False else "wv004"],
]
batch_rows = [0, ROWS - 1, alias_rows[3], 4]

filled = sorted({row for row in vecs.key2row.values()})


def ms_entry(q, n, sort):
    keys, best_rows, scores = vecs.most_similar(
        np.asarray([q], dtype="float32"), batch_size=1024, n=n, sort=sort
    )
    return {
        "query": [float(x) for x in q],
        "n": n,
        "sort": sort,
        "keys": [int(k) for k in keys[0]],
        "best_rows": [int(r) for r in best_rows[0]],
        "scores": [float(s) for s in scores[0]],
    }


queries = [
    ("row3", data[3].copy()),
    ("mix_7_11", data[7] + data[11]),
    ("scaled_7", data[7] * np.float32(2.0)),
    ("row50_neg", -data[50]),
]
most_similar = [ms_entry(q, 1, True) for _, q in queries]
most_similar += [ms_entry(q, 3, True) for _, q in queries]
most_similar += [ms_entry(queries[0][1], 5, True)]

# ---------------------------------------------------------------------------
# 3. Doc/Token/Span/Lexeme semantics (spacy-core)
# ---------------------------------------------------------------------------
doc_defs = [
    ["wv000", "wv001", "wv002"],
    ["wv010", "oov0", "wv011"],
    ["oov1", "oov2"],
    ["wv005"],
    ["alias00", "wv000"],
]


def mkdoc(items):
    words_l = list(items)
    spaces_l = [True] * (len(words_l) - 1) + [False]
    return Doc(vocab, words=words_l, spaces=spaces_l)


docs = [mkdoc(d) for d in doc_defs]
empty_doc = Doc(vocab, words=[], spaces=[])
docs.append(empty_doc)

doc_fx = []
for di, d in enumerate(docs):
    entry = {
        "words": doc_defs[di] if di < len(doc_defs) else [],
        "doc_vector": d.vector.tolist(),
        "doc_norm": float(d.vector_norm),
        "doc_has_vector": bool(d.has_vector),
        "token_vectors": {
            str(i): t.vector.tolist() for i, t in enumerate(d) if i < 3
        },
        "token_has_vector": {str(i): bool(t.has_vector) for i, t in enumerate(d)},
        "token_norms": {str(i): float(t.vector_norm) for i, t in enumerate(d)},
    }
    if len(d) >= 2:
        span = d[:2]
        entry["span_vector"] = span.vector.tolist()
        entry["span_norm"] = float(span.vector_norm)
        entry["span_has_vector"] = bool(span.has_vector)
    doc_fx.append(entry)

sims = []


def sim_entry(name, value):
    sims.append({"name": name, "value": float(value)})


# identical objects -> attr shortcuts / exact 1.0
sim_entry("doc1_doc1", docs[0].similarity(docs[0]))
sim_entry("doc3_doc3_oov_attrs_equal", docs[2].similarity(docs[2]))
sim_entry("doc4_doc4", docs[4].similarity(docs[4]))
sim_entry("empty_empty", empty_doc.similarity(empty_doc))
sim_entry("t_wv000_t_wv000", docs[0][0].similarity(docs[0][0]))
# token-token cross words
sim_entry("t_wv000_t_wv001", docs[0][0].similarity(docs[0][1]))
sim_entry("t_wv000_t_oov", docs[0][0].similarity(docs[1][1]))
sim_entry("t_oov_t_oov_same_word", docs[1][1].similarity(docs[2][0]) if False else docs[2][0].similarity(docs[2][1]))
# alias shares the vector row with wv000 -> cosine ~1.0 (no attr shortcut:
# different orth hashes)
sim_entry("t_alias00_t_wv000", docs[4][0].similarity(docs[0][0]))
# cross-type: token vs doc (no shortcut in Python even for single-token docs)
sim_entry("t_wv005_doc_single", docs[3][0].similarity(docs[3]))
sim_entry("doc_single_t_wv005", docs[3].similarity(docs[3][0]))  # 1.0 shortcut
sim_entry("t_wv010_doc2", docs[1][0].similarity(docs[1]))
sim_entry("doc1_doc2", docs[0].similarity(docs[1]))
sim_entry("doc1_doc3", docs[0].similarity(docs[2]))
sim_entry("doc2_doc1", docs[1].similarity(docs[0]))
sim_entry("doc1_doc4", docs[0].similarity(docs[4]))
# zero-norm operand -> 0.0
sim_entry("doc3_doc1_all_oov", docs[2].similarity(docs[0]))
sim_entry("t_oov_t_wv000", docs[2][0].similarity(docs[0][0]))
# spans
sp1 = docs[0][:2]
sp2 = docs[1][:2]
sim_entry("sp1_sp1", sp1.similarity(sp1))
sim_entry("sp1_sp2", sp1.similarity(sp2))
sim_entry("sp1_doc1", sp1.similarity(docs[0]))
sim_entry("sp1_t_wv000", sp1.similarity(docs[0][0]))
sim_entry("doc1_sp1", docs[0].similarity(sp1))
sim_entry("t_wv000_sp1", docs[0][0].similarity(sp1))
# doc vs span of same tokens, equal length + attrs equal -> 1.0
sim_entry("doc1_span_of_doc1", docs[0].similarity(docs[0][: len(docs[0])]))

lexeme_ranks = {}
for w in words[:10] + aliases[:5] + oov_words:
    lexeme_ranks[w] = int(vocab[w].rank)

vectors_fixtures = {
    "rows": ROWS,
    "dims": DIMS,
    "name": "synthetic",
    "lookups": lookups,
    "oov_hashes": [int(h) for h in oov_hash.values()],
    "get_batch": {"keys": [int(k) for k in batch_keys], "rows": batch_rows},
    "filled_rows": filled,
    "most_similar": most_similar,
    "docs": doc_fx,
    "similarities": sims,
    "lexeme_ranks": lexeme_ranks,
    "oov_rank": 18446744073709551615,
}
with open(os.path.join(VEC_FIX, "vectors_fixtures.json"), "w") as f:
    json.dump(vectors_fixtures, f, indent=1)

# ---------------------------------------------------------------------------
# 4. MultiHashEmbed(include_static_vectors=True) graph fixture
# ---------------------------------------------------------------------------
WIDTH, NORM_ROWS = 16, 32
model = MultiHashEmbed(
    width=WIDTH,
    attrs=["NORM", "PREFIX", "SUFFIX", "SHAPE"],
    rows=[NORM_ROWS, 16, 16, 16],
    include_static_vectors=True,
)

graph_docs = [mkdoc(d) for d in doc_defs[:3] + [["wv007", "oov3", "alias05", "wv013"]]]
model.initialize(X=graph_docs)

rng2 = np.random.RandomState(7)


def set_params(model, rng):
    name = model.name.split("(")[0]
    if name == "hashembed":
        nO, nV = model.get_dim("nO"), model.get_dim("nV")
        model.set_param("E", rng.uniform(-0.5, 0.5, (nV, nO)).astype("float32"))
    elif name == "static_vectors":
        nO, nM = model.get_dim("nO"), model.get_dim("nM")
        model.set_param("W", rng.uniform(-0.5, 0.5, (nO, nM)).astype("float32"))
    elif name == "maxout":
        nO, nI, nP = model.get_dim("nO"), model.get_dim("nI"), model.get_dim("nP")
        model.set_param("W", rng.uniform(-0.5, 0.5, (nO, nP, nI)).astype("float32"))
        model.set_param("b", rng.uniform(-0.5, 0.5, (nO, nP)).astype("float32"))
    elif name == "layernorm":
        nI = model.get_dim("nI")
        model.set_param("G", rng.uniform(0.5, 1.5, (nI,)).astype("float32"))
        model.set_param("b", rng.uniform(-0.5, 0.5, (nI,)).astype("float32"))
    for layer in model.layers:
        set_params(layer, rng)


set_params(model, rng2)


def find_node(model, name):
    if model.name == name:
        return model
    for layer in model.layers:
        found = find_node(layer, name)
        if found is not None:
            return found
    return None


static_node = find_node(model, "static_vectors")
W_static = static_node.get_param("W")
print("static_vectors dims:", static_node.get_dim("nO"), static_node.get_dim("nM"))

# batch incl. an empty doc (lengths [3, 2, 0, 4]) and an all-OOV doc case
batch_docs = graph_docs + [empty_doc]
Y = model.predict(batch_docs)
lengths = [len(d) for d in batch_docs]
assert [y.shape[0] for y in Y] == lengths, ([y.shape for y in Y], lengths)

# feature matrices exactly as the Rust seam must supply them:
# NORM, PREFIX, SUFFIX, SHAPE + ORTH appended (the StaticVectors ids).
attr_ids = [spacy.attrs.NORM, spacy.attrs.PREFIX, spacy.attrs.SUFFIX,
            spacy.attrs.SHAPE, spacy.attrs.ORTH]
feats = [np.asarray(d.to_array(attr_ids), dtype="uint64").reshape(len(d), len(attr_ids)) for d in batch_docs]

# StaticVectors layer standalone I/O (ids -> W projection, rows<0 zeroed)
sv_ids = np.concatenate([np.asarray(d.to_array([spacy.attrs.ORTH]), dtype="uint64").reshape(len(d)) for d in batch_docs])
sv_out = static_node.predict(batch_docs)
assert sv_out.data.shape == (int(sv_out.lengths.sum()), WIDTH)

np.savez(
    os.path.join(NN_DATA, "staticvectors_io.npz"),
    vectors_data=vecs.data,
    feats_0=feats[0],
    feats_1=feats[1],
    feats_2=feats[2],
    feats_3=feats[3],
    feats_4=feats[4],
    sv_ids=sv_ids,
    sv_W=W_static,
    sv_out=sv_out.data,
    out_0=Y[0],
    out_1=Y[1],
    out_2=Y[2],
    out_3=Y[3],
    out_4=Y[4],
)
meta = {
    "width": WIDTH,
    "lengths": lengths,
    "key2row": {str(k): int(v) for k, v in vecs.key2row.items()},
    "n_rows": ROWS,
    "n_dims": DIMS,
    "feats_cols": ["NORM", "PREFIX", "SUFFIX", "SHAPE", "ORTH"],
    "sv_lengths": [int(x) for x in sv_out.lengths],
    "words": sorted(set(words + aliases + oov_words)),
}
with open(os.path.join(NN_DATA, "staticvectors_meta.json"), "w") as f:
    json.dump(meta, f, indent=1)

blob = model.to_bytes()
with open(os.path.join(NN_FIX, "staticvectors_mhe.bin"), "wb") as f:
    f.write(blob)
print("blob bytes:", len(blob))

# StaticVectors._handle_empty: all-empty batch through the layer alone
# (the full graph cannot run an all-empty batch in Python — the embedding
# branch's gemm fails on the (0, 0) flatten — so only the layer is probed).
sv_empty = static_node.predict([empty_doc, empty_doc])
np.savez(
    os.path.join(NN_DATA, "staticvectors_empty.npz"),
    sv_ids=np.zeros((0,), dtype="uint64"),
    sv_out=sv_empty.data,
)
with open(os.path.join(NN_DATA, "staticvectors_empty.json"), "w") as f:
    json.dump({"sv_lengths": [int(x) for x in sv_empty.lengths],
               "nO": WIDTH}, f)

# ---------------------------------------------------------------------------
# 5. en_core_web_md probe (only when the model is installed)
# ---------------------------------------------------------------------------
try:
    import en_core_web_md

    md_path = os.path.join(
        os.path.dirname(en_core_web_md.__file__), "en_core_web_md-3.8.0"
    )
    md_vocab = Vocab().from_disk(os.path.join(md_path, "vocab"))
    mv = md_vocab.vectors
    print("md vectors:", mv.shape, "keys:", mv.n_keys)
    probe_keys = []
    sampled = 0
    for key, row in mv.key2row.items():
        if sampled >= 48:
            break
        probe_keys.append((int(key), int(row)))
        sampled += 1
    probe = {
        "shape": [int(mv.shape[0]), int(mv.shape[1])],
        "n_keys": int(mv.n_keys),
        "cfg": srsly.read_json(os.path.join(md_path, "vocab", "vectors.cfg")),
        "keys_rows": probe_keys,
        "vectors_slice": {
            str(key): mv.data[row][:8].tolist() for key, row in probe_keys[:16]
        },
    }
    q = mv.data[probe_keys[0][1]].copy()
    q2 = mv.data[probe_keys[1][1]] + mv.data[probe_keys[2][1]]
    for tag, query, n in [("q0", q, 1), ("q0", q, 3), ("qmix", q2, 3)]:
        keys, best_rows, scores = mv.most_similar(
            np.asarray([query], dtype="float32"), batch_size=1024, n=n, sort=True
        )
        probe.setdefault("most_similar", []).append(
            {
                "tag": tag,
                "n": n,
                "keys": [int(k) for k in keys[0]],
                "best_rows": [int(r) for r in best_rows[0]],
                "scores": [float(s) for s in scores[0]],
            }
        )
    with open(os.path.join(VEC_FIX, "md_probe.json"), "w") as f:
        json.dump(probe, f, indent=1)
    print("md probe written,", os.path.getsize(os.path.join(VEC_FIX, "md_probe.json")), "bytes")
except ImportError:
    print("en_core_web_md not installed; skipping md probe")

print("done")
