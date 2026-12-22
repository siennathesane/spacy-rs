"""Generate the committed synthetic floret fixture (small dims) + ground
truth JSON, using spaCy's Vectors in floret mode (spaCy 3.8.21).

The fixture exercises the exact vectors.pyx floret paths:
- from_disk of a floret vocab dir (vectors npy + key2row {} + vectors.cfg
  with mode floret + strings.json)
- getitem/get_batch composition incl. OOV words, duplicate keys in a
  batch, empty-string keys (all-empty batch shortcut + mixed batch
  zero rows), unicode words
- hash_count=4 with hash_seed=0 (all four 128-bit chunks used) and a
  second cfg with hash_count=2/hash_seed=2166136261 (fi-style)
- n_keys=-1, contains always true, E858 on find/most_similar, E018 for
  an uninterned hash, add() no-op

Run: .venv/bin/python -I scratch/floret/gen_floret_fixture.py
Writes:
  crates/spacy-vectors/tests/fixtures/synthetic_floret_vectors/  (vocab dir)
  crates/spacy-vectors/tests/fixtures/floret_fixtures.json       (ground truth)
"""
import json
import pathlib

import numpy
import spacy
from spacy.strings import StringStore
from spacy.vectors import Vectors

assert spacy.__version__ == "3.8.21", spacy.__version__

# NOTE: floats are serialized with the stdlib json module (repr-based,
# round-trip exact), NOT srsly.write_json: srsly/ujson truncates floats
# at ~10 decimal places, which can land a re-parsed value on a neighboring
# float32 (the differential tests assert bit-exact vectors).

ROOT = pathlib.Path("/Users/sienna/Development/spacy-rs")
FIX = ROOT / "crates/spacy-vectors/tests/fixtures"

ROWS, DIMS = 97, 8  # prime row count so modulo wraps unevenly
rng = numpy.random.default_rng(42)
data = rng.standard_normal((ROWS, DIMS)).astype("float32")
# some zero rows (exercise 0-norm paths downstream)
data[3] = 0.0
data[50] = 0.0

words = [
    "sana", "kissa", "koira", "talo", "metsä", "järvi", "aurinko", "vuosi",
    "ä", "ö", "a", "ab", "abc", "abcd", "abcde", "kfleifjlseifjslijfesf",
    "ÄÖÅ", "xy",
]

def build(minn, maxn, hash_count, hash_seed):
    store = StringStore(words)
    v = Vectors(
        mode="floret",
        data=data.copy(),
        minn=minn,
        maxn=maxn,
        hash_count=hash_count,
        hash_seed=hash_seed,
        bow="<",
        eow=">",
        attr=65,
        strings=store,
    )
    return v

# fixture A: hash_count=4, seed 0 (uses all four chunks)
vec_a = build(2, 3, 4, 0)
# fixture B: fi-style hash_count=2, seed 2166136261
vec_b = build(4, 5, 2, 2166136261)

out = {
    "rows": ROWS,
    "dims": DIMS,
    "words": words,
    "oov_words": [
        "kissaanauratvallayöllä", "zzzz", "qqq", "A", "abcd",  # abcd IS in vocab (alias case)
        "sanaa", "ät", "öööööö",
    ],
    "facts": {},
    "tables": {},
}

for name, vecs, cfg in [
    ("a", vec_a, {"mode": "floret", "minn": 2, "maxn": 3, "hash_count": 4,
                  "hash_seed": 0, "bow": "<", "eow": ">", "attr": 65}),
    ("b", vec_b, {"mode": "floret", "minn": 4, "maxn": 5, "hash_count": 2,
                  "hash_seed": 2166136261, "bow": "<", "eow": ">", "attr": 65}),
]:
    # intern every lookup word FIRST so to_disk's strings.json contains
    # them (like the real model, where the store holds all interned
    # strings); to_disk writes the whole floret vocab dir (strings +
    # vectors + key2row + vectors.cfg)
    for w in words + out["oov_words"]:
        vecs.strings.add(w)
    d = FIX / f"synthetic_floret_vectors_{name}"
    vecs.to_disk(d)
    # sanity: the cfg on disk matches the expected payload
    with (d / "vectors.cfg").open() as f:
        on_disk = json.load(f)
    assert on_disk == cfg, (on_disk, cfg)
    assert (d / "key2row").read_bytes() == b"\x80", (d / "key2row").read_bytes()

    # ngram structure probes
    ngram_probe = {}
    for w in ["a", "ab", "sana", "kissaanauratvallayöllä"]:
        ngrams = vecs._get_ngrams(w)
        hashes = [vecs._get_ngram_hashes(g) for g in ngrams]
        rows = [h % vecs.data.shape[0] for hs in hashes for h in hs]
        ngram_probe[w] = {
            "padded": vecs.bow + w + vecs.eow,
            "ngrams": ngrams,
            "hashes": hashes,
            "rows": rows,
        }

    # lookups: str-key getitem (composition), for vocab + OOV words
    lookups = {}
    for w in words + out["oov_words"]:
        key = vecs.strings.add(w)
        v = vecs[key]
        lookups[w] = {"key": key, "vector": [float(x) for x in v]}

    # int-key getitem must agree with str-key
    for w in words[:5]:
        assert numpy.array_equal(vecs[vecs.strings.add(w)], vecs[w])

    # batches: mixed exact/OOV/empty, duplicates, order preservation
    batch_words = [words[0], "", out["oov_words"][0], words[0], "", "koira"]
    batch_vecs = vecs.get_batch(batch_words)
    batch = {
        "words": batch_words,
        "keys": [vecs.strings.add(w) for w in batch_words],
        "vectors": [[float(x) for x in row] for row in batch_vecs],
    }
    # empty batch (sum of lengths == 0) -> zero matrix
    empty_batch = {
        "words": ["", "", ""],
        "keys": [0, 0, 0],
        "vectors": [[float(x) for x in row] for row in vecs.get_batch(["", "", ""])],
    }
    # duplicate OOV keys in one batch (dedup within get_batch)
    dup_batch = {
        "words": ["zzzz", "zzzz", words[1]],
        "keys": [vecs.strings.add("zzzz")] * 2 + [vecs.strings.add(words[1])],
        "vectors": [[float(x) for x in row] for row in vecs.get_batch(["zzzz", "zzzz", words[1]])],
    }

    # API facts (floret mode)
    facts = {
        "mode": vecs.mode,
        "minn": vecs.minn,
        "maxn": vecs.maxn,
        "hash_count": vecs.hash_count,
        "hash_seed": vecs.hash_seed,
        "bow": vecs.bow,
        "eow": vecs.eow,
        "attr": vecs.attr,
        "shape": list(vecs.shape),
        "n_keys": vecs.n_keys,
        "is_full": vecs.is_full,
        "contains_oov": "zzzz" in vecs or vecs.strings.add("zzzz") in vecs,
        "contains_arbitrary_int": 12345 in vecs,
    }
    try:
        vecs.find(key=vecs.strings.add(words[0]))
        facts["find_raises"] = False
    except ValueError as e:
        facts["find_raises"] = True
        facts["find_error"] = str(e)
    try:
        vecs.most_similar(vecs[words[0]].reshape(1, -1))
        facts["most_similar_raises"] = False
    except ValueError as e:
        facts["most_similar_raises"] = True
        facts["most_similar_error"] = str(e)[:100]
    import warnings
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        facts["add_returns"] = int(vecs.add(12345, row=0))
        facts["add_warns"] = len(wlist) > 0 and "W115" in str(wlist[0].message)
    try:
        vecs.get_batch([9876543210987654321])
        facts["uninterned_hash_raises"] = False
    except KeyError as e:
        facts["uninterned_hash_raises"] = True
        facts["uninterned_hash_error"] = str(e)[:100]

    out["tables"][name] = {
        "cfg": cfg,
        "dir": d.name,
        "ngram_probe": ngram_probe,
        "lookups": lookups,
        "batch": batch,
        "empty_batch": empty_batch,
        "dup_batch": dup_batch,
        "facts": facts,
    }

dest = FIX / "floret_fixtures.json"
with dest.open("w") as f:
    json.dump(out, f, ensure_ascii=False)
print("wrote", dest, dest.stat().st_size, "bytes")
for name in ("a", "b"):
    d = FIX / f"synthetic_floret_vectors_{name}"
    print(name, {x.name: x.stat().st_size for x in d.iterdir()})
