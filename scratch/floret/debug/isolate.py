# Isolate thinc reduce_mean on column slices of the tie dims and compare
# with the f64 two-step fma emulation + plain muladd.
import json, struct
import numpy as np
import spacy, fi_core_news_md
from thinc.api import get_current_ops

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors
ops = get_current_ops()
print("ops:", type(ops).__name__)

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def fma_emul(vals, s):
    acc = np.float32(0)
    for v in vals:
        acc = np.float32(np.float64(s) * np.float64(v) + np.float64(acc))
    return acc

def muladd(vals, s):
    acc = np.float32(0)
    for v in vals:
        acc = np.float32(acc + np.float32(s * v))
    return acc

for word, dim in [("Suomenlahti", 75), ("Työelämä", 37), ("kirjat", 90), ("lumesta", 173)]:
    rows = rows_for(word)
    n = len(rows)
    col = vecs.data[rows, dim].copy()          # (n,) values in gather order
    X = col.reshape(n, 1).astype(np.float32)   # (n,1)
    lengths = np.array([n], dtype=np.int32)
    out = ops.reduce_mean(X, lengths)
    got = out[0, 0]
    want = np.float32(probe["lookups"][word]["vector"][dim])
    s = np.float32(np.float64(1.0) / np.float64(n))
    print(f"{word}[{dim}] n={n}")
    print(f"   thinc full-vector want : {want!r} bits {struct.unpack('<I', struct.pack('<f', float(want)))[0]:08x}")
    print(f"   thinc reduce_mean slice: {got!r} bits {struct.unpack('<I', struct.pack('<f', float(got)))[0]:08x} {'SAME' if got == want else 'DIFF'}")
    print(f"   fma emulation          : {fma_emul(col, s)!r}")
    print(f"   muladd emulation       : {muladd(col, s)!r}")
