# Width dependence of thinc's reduce_mean: (n, W) for various W.
import numpy as np
import spacy, fi_core_news_md
from thinc.api import get_current_ops
import struct

nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors
ops = get_current_ops()

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]

for word, dim, want_bits in [("kirjat", 90, 0x38bcb92d), ("Suomenlahti", 75, 0x3a0441cc)]:
    rows = rows_for(word)
    n = len(rows)
    col = vecs.data[rows, dim].astype(np.float32)
    print(f"{word}[{dim}] n={n} want {want_bits:08x}")
    for W in (1, 2, 3, 4, 5, 8, 16, 20, 64, 300):
        X = np.tile(col.reshape(n, 1), (1, W)).astype(np.float32)
        lengths = np.array([n], dtype=np.int32)
        out = ops.reduce_mean(X, lengths)
        b = bits(out[0, 0])
        print(f"   W={W:4d}: {b:08x} {'==want' if b == want_bits else ''}")
    # row order shuffle (same multiset): does the full-width result move?
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    X = np.tile(col[perm].reshape(n, 1), (1, 300)).astype(np.float32)
    out = ops.reduce_mean(X, np.array([n], dtype=np.int32))
    print(f"   W=300 shuffled rows: {bits(out[0,0]):08x}")
