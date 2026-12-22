# Variant C: acc = f32(f64(acc) + f64(scale)*f64(y)) per row — emulates
# single-rounded fma via f64 (exact product + exact acc in f64, one f64
# rounding then one f32 rounding).
import json
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def variant_c(word):
    rows = rows_for(word)
    scale = np.float64(1.0) / np.float64(len(rows))
    scale = np.float32(scale)
    acc = np.zeros(300, dtype=np.float32)
    for r in rows:
        acc = (acc.astype(np.float64) + np.float64(scale) * vecs.data[r].astype(np.float64)).astype(np.float32)
    return acc

def muladd(word):
    rows = rows_for(word)
    scale = np.float32(1.0 / len(rows))
    acc = np.zeros(300, dtype=np.float32)
    for r in rows:
        acc += scale * vecs.data[r]
    return acc

bad_c, bad_a = [], []
for w, l in probe["lookups"].items():
    want = np.array(l["vector"], dtype=np.float32)
    dc = np.abs(variant_c(w).astype(np.float64) - want.astype(np.float64)).max()
    da = np.abs(muladd(w).astype(np.float64) - want.astype(np.float64)).max()
    if dc > 0: bad_c.append((float(dc), w))
    if da > 0: bad_a.append((float(da), w))
print("variant C (per-row f64->f32):", len(bad_c), "words differ;", "max:", max(bad_c) if bad_c else None)
print("mul+add:", len(bad_a), "words differ; max:", max(bad_a) if bad_a else None)
