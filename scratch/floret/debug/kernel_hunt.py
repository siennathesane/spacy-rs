# Brute-force the exact reduce_mean arithmetic on the 4 tie dims.
import json
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

CASES = [("Suomenlahti", 75), ("Työelämä", 37), ("kirjat", 90), ("lumesta", 173)]

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

for word, dim in CASES:
    want = np.float32(probe["lookups"][word]["vector"][dim])
    rows = rows_for(word)
    scale32 = np.float32(np.float64(1.0) / np.float64(len(rows)))
    # (1) mul+add f32 sequential
    a = np.float32(0)
    for r in rows:
        a = np.float32(a + np.float32(scale32 * vecs.data[r, dim]))
    # (2) f64 per-row -> f32 each row (variant C)
    b = np.float32(0)
    for r in rows:
        b = np.float32(np.float64(b) + np.float64(scale32) * np.float64(vecs.data[r, dim]))
    # (3) f64 accumulate whole segment -> f32 once
    c = np.float64(0)
    for r in rows:
        c += np.float64(scale32) * np.float64(vecs.data[r, dim])
    c = np.float32(c)
    # (4) f64 accumulate raw sum, divide at end, -> f32
    d = np.float64(0)
    for r in rows:
        d += np.float64(vecs.data[r, dim])
    d = np.float32(np.float32(d) * scale32)
    # (5) numpy mean of gathered rows
    e = vecs.data[rows, dim].mean(axis=0, dtype=np.float32)
    # (6) numpy mean in f64 then f32
    f = np.float32(vecs.data[rows, dim].mean(axis=0, dtype=np.float64))
    # (7) scale applied first row only? skip. mul+add with per-row f32 scale mul via fma emulation b vs a...
    print(f"{word}[{dim}] want={want!r} n={len(rows)} scale={scale32!r}")
    print(f"   muladd      {a!r} {'MATCH' if a == want else ''}")
    print(f"   f64perrow   {b!r} {'MATCH' if b == want else ''}")
    print(f"   f64total    {c!r} {'MATCH' if c == want else ''}")
    print(f"   sum*scale   {d!r} {'MATCH' if d == want else ''}")
    print(f"   npmean f32  {e!r} {'MATCH' if e == want else ''}")
    print(f"   npmean f64  {f!r} {'MATCH' if f == want else ''}")
