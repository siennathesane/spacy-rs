"""Ground-truth probe for fi_core_news_md 3.8.0 floret vectors (spaCy 3.8.21).

Dumps:
- vectors mode/cfg fields, data shape
- murmurhash.hash128_x64 raw values for sample strings (seed from vectors.cfg)
- ngram lists + hash rows for sample words (the exact vectors.pyx algorithm)
- vector lookups (in-vocab + OOV + empty/mixed batches) -> JSON for the
  env-gated Rust differential test (crates/spacy-vectors/tests/differential.rs)
- floret API surface facts (__contains__, n_keys, find/most_similar errors,
  add/setitem warnings, get_vector for OOV)

Run: .venv/bin/python -I scratch/floret/probe_fi.py
Writes: scratch/floret/fi_probe.json (+ prints facts)
"""
import json
import pathlib

import numpy
import spacy
from spacy.vectors import Vectors

# NOTE: floats are serialized with the stdlib json module (repr-based,
# round-trip exact), NOT srsly.write_json: srsly/ujson truncates floats
# at ~10 decimal places, which corrupts small-magnitude f32 values (the
# floret means are ~1e-4, where that truncation spans several ulps) and
# the differential test would compare against wrong bits.

assert spacy.__version__ == "3.8.21", spacy.__version__
import fi_core_news_md

assert fi_core_news_md.__version__ == "3.8.0", fi_core_news_md.__version__

model_dir = pathlib.Path(fi_core_news_md.__file__).parent / "fi_core_news_md-3.8.0"

nlp = spacy.load("fi_core_news_md")
vocab = nlp.vocab
vecs = vocab.vectors

facts = {}
facts["mode"] = vecs.mode
facts["minn"] = vecs.minn
facts["maxn"] = vecs.maxn
facts["hash_count"] = vecs.hash_count
facts["hash_seed"] = vecs.hash_seed
facts["bow"] = vecs.bow
facts["eow"] = vecs.eow
facts["attr"] = vecs.attr
facts["attr_name"] = {v: k for k, v in __import__("spacy.attrs", fromlist=["IDS"]).IDS.items()}[vecs.attr]
facts["shape"] = list(vecs.shape)
facts["dtype"] = str(vecs.data.dtype)
facts["n_keys"] = vecs.n_keys
facts["key2row_len"] = len(vecs.key2row)
facts["name"] = vecs.name
print(json.dumps(facts, indent=1))

# tok2vec config: does the md model embed StaticVectors (include_static_vectors)?
cfg = nlp.config
for name, comp in cfg["components"].items():
    s = json.dumps(comp)
    if "include_static_vectors" in s:
        print("component", name, "include_static_vectors:",
              comp.get("model", {}).get("embed", {}).get("include_static_vectors", "?"))

# murmurhash ground truth: hash128_x64 is a Cython cdef (not exposed to
# Python), so probe it through a synthetic floret Vectors with hash_count=4
# (identical code path: _get_ngram_hashes -> hash128_x64 -> 4 uint32 chunks).
seed = vecs.hash_seed
hash_probe_vecs = Vectors(
    mode="floret",
    data=numpy.zeros((1, 1), dtype="float32"),  # _get_ngram_hashes never reads data
    hash_count=4,
    hash_seed=seed,
)
hash_probe = {}
for s in ["<sana>", "<ki>", "<kissa>", "sana", "", "<ki>issakissa>",
          "ngram_size_lorem_ipsum", "a"]:
    chunks = hash_probe_vecs._get_ngram_hashes(s)
    b = s.encode("utf8")
    hash_probe[s] = {"bytes_len": len(b), "chunks": chunks}
    print("hash128_x64", repr(s), "seed", seed, "-> chunks", chunks,
          "rows%N:", [c % vecs.data.shape[0] for c in chunks])
# seed 0 probe (synthetic fixtures use hash_seed=0)
seed0_vecs = Vectors(mode="floret", data=numpy.zeros((1, 1), dtype="float32"),
                     hash_count=4, hash_seed=0)
seed0_probe = {s: seed0_vecs._get_ngram_hashes(s)
               for s in ["", "<a>", "<ki>", "ab>", "xyz>"]}
print("seed0 chunks:", seed0_probe)
facts["hash_probe"] = hash_probe
facts["hash_probe_seed0"] = seed0_probe

# ngram structure for sample words (exact _get_ngrams semantics)
ngram_probe = {}
for w in ["ki", "sana", "kissa", "autoilijalla"]:
    padded = vecs.bow + w + vecs.eow
    ngrams = vecs._get_ngrams(w)
    ngram_probe[w] = {
        "padded": padded,
        "padded_len_chars": len(padded),
        "n_ngrams": len(ngrams),
        "ngrams": ngrams,
    }
    ngram_rows = [
        h % vecs.data.shape[0]
        for ngram in ngrams
        for h in vecs._get_ngram_hashes(ngram)
    ]
    ngram_probe[w]["ngram_rows"] = ngram_rows
    print(w, "->", len(ngrams), "ngrams,", len(ngram_rows), "hash rows")
facts["ngram_probe"] = ngram_probe

# word lookups: in-vocab words + OOV words. Keys are ORTH hashes of the
# surface/lower strings; strings.json must intern them for as_string().
words_in = []
doc = nlp("Suomi on pohjoismainen maa. Helsingissä asuu noin 650 000 ihmistä. "
          "Kissa istuu pöydällä ja koiri juoksee metsässä. Sininen valo "
          "heijastuu talvella lumesta. Lasten kirjat ovat pöydällä. "
          "Ruotsi ja Norja ovat Suomen naapurimaita. Suomenlahti sijaitsee "
          "etelässä. Presidentti piti puheen eduskunnassa torstaina. "
          "Talvi oli tänä vuonna lämmin ja luminen. Työelämä muuttuu "
          "teknologian myötä nopeasti.")
for tok in doc:
    # floret `has_vector` is always True (`key in vectors` -> True); use
    # vocab lexeme membership to select words seen in training
    if tok.text in vocab and tok.text not in words_in:
        words_in.append(tok.text)
words_in = words_in[:45]
words_oov = [
    "kissanhatkutiepöllö", "floretblorpxyz", "tkrsanaa", "kissaaaa",
    "vvvvvvvv", "e", "ai", "aaabbbcccdddeee", "yöaikaanmenisi",
    "alkusaatanaillalla",
]
print("in-vocab words:", len(words_in), "oov words:", len(words_oov))

lookups = {}
for w in words_in + words_oov:
    key = vocab.strings.add(w)
    v = vecs[key]  # int-key getitem -> floret composition
    lookups[w] = {
        "key": key,
        "vector": [float(x) for x in v],
        "is_zero": bool(numpy.all(v == 0)),
    }

# in-vocab exactness: an in-vocab word should NOT be composed of its ngrams
w0 = words_in[0]
key0 = vocab.strings.add(w0)
padded0 = vecs.bow + w0 + vecs.eow
rows0 = [h % vecs.data.shape[0] for h in vecs._get_ngram_hashes(padded0)]
mean0 = vecs.data[rows0].mean(axis=0)
facts["in_vocab_word"] = w0
facts["in_vocab_key"] = key0
facts["whole_word_rows"] = rows0
facts["whole_word_mean_differs_from_lookup"] = bool(not numpy.allclose(mean0, vecs[key0]))
print("in-vocab", repr(w0), "whole-word-only mean differs from lookup:",
      facts["whole_word_mean_differs_from_lookup"])
# is it the exact stored row? floret in-vocab words are stored per ngram-mean;
# check whether lookup == mean over ALL ngrams
rows_all = [h % vecs.data.shape[0]
            for ngram in vecs._get_ngrams(w0)
            for h in vecs._get_ngram_hashes(ngram)]
mean_all = vecs.data[rows_all].mean(axis=0)
facts["ngram_mean_matches_lookup"] = bool(numpy.allclose(mean_all, vecs[key0], atol=1e-6))
print("full ngram mean matches lookup:", facts["ngram_mean_matches_lookup"])

# batches (order + empty-string handling)
batch = [words_in[0], "", words_oov[0], words_in[1], ""]
batch_keys = [vocab.strings.add(w) for w in batch]
bv = vecs.get_batch(batch_keys)
facts["batch"] = {
    "words": batch,
    "keys": batch_keys,
    "vectors": [[float(x) for x in row] for row in bv],
}
# string-key batch (same thing; exercises as_string on str)
bv2 = vecs.get_batch(batch)
assert numpy.array_equal(bv, bv2)
# single-word getitem vs batch row consistency
assert numpy.array_equal(vecs[words_in[0]], vecs.get_batch([words_in[0]])[0])

# API surface
facts["contains_oov"] = vocab.strings.add(words_oov[0]) in vecs
facts["contains_any_int"] = 12345678901234567 in vecs
try:
    vecs.find(key=vocab.strings.add(words_in[0]))
    facts["find_raises"] = False
except ValueError as e:
    facts["find_raises"] = True
    facts["find_error"] = str(e)[:120]
try:
    q = vecs[words_in[0]].reshape(1, -1)
    vecs.most_similar(q)
    facts["most_similar_raises"] = False
except ValueError as e:
    facts["most_similar_raises"] = True
    facts["most_similar_error"] = str(e)[:120]
import warnings
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    row = vecs.add(999, row=0)
    facts["add_warns"] = [str(x.message)[:80] for x in wlist]
    facts["add_returns"] = int(row)
# E018: a hash never interned cannot be resolved by as_string
try:
    vecs.get_batch([12345678901234567])
    facts["uninterned_hash_raises"] = False
except KeyError as e:
    facts["uninterned_hash_raises"] = True
    facts["uninterned_hash_error"] = str(e)[:120]

# vocab-level: get_vector for OOV token, has_vector semantics
facts["vocab_has_vector_oov"] = vocab.has_vector(words_oov[0])
gv = vocab.get_vector(words_oov[0])
assert numpy.allclose(gv, vecs[vocab.strings.add(words_oov[0])])
facts["vocab_get_vector_matches"] = True

out = {"facts": facts, "lookups": lookups}
dest = pathlib.Path(__file__).parent / "fi_probe.json"
with dest.open("w") as f:
    json.dump(out, f, ensure_ascii=False)
print("wrote", dest, dest.stat().st_size, "bytes")
