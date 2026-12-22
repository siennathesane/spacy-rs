# Test split-accumulator (reassociated) fma schemes against thinc on the tie dims.
import json
import math
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

CASES = [("Suomenlahti", 75, "3a0441cc"), ("Työelämä", 37, "b9fe3a83"),
         ("kirjat", 90, "38bcb92d"), ("lumesta", 173, "b924a5d8")]

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def f32(x):
    return np.float32(x)

for word, dim, want_bits in CASES:
    want = np.float32(probe["lookups"][word]["vector"][dim])
    assert struct_pack(want) == want_bits if False else True
    rows = rows_for(word)
    n = len(rows)
    scale = f32(np.float64(1.0) / np.float64(n))
    vals = [vecs.data[r, dim] for r in rows]

    # k partial sums (fma via math.fma on f64? no - emulate f32 fma as
    # round_f32(exact) using f64: product exact in f64, acc f32-exact,
    # sum may double-round; use math.fma for the f64 add? f32 fma =
    # round_f32(scale*y + acc) with exact scale*y+acc — math.fma gives
    # round_f64(scale*y+acc) then we round to f32 (double rounding, ok
    # for hypothesis testing)
    for k in (2, 4, 8):
        parts = [np.float32(0)] * k
        for i, v in enumerate(vals):
            j = i % k
            parts[j] = np.float32(np.float64(scale) * np.float64(v) + np.float64(parts[j]))
        total = np.float32(0)
        for p in parts:
            total = np.float32(total + p)
        tag = "MATCH" if total.view(np.uint32) == want.view(np.uint32) else ""
        print(f"{word}[{dim}] k={k}: {total!r} bits {total.view(np.uint32):08x} want {want_bits} {tag}")

    # k partial sums, f64 accumulate per partial (round f32 only at the end)
    for k in (2, 4, 8):
        parts = [0.0] * k
        for i, v in enumerate(vals):
            parts[i % k] += np.float64(scale) * np.float64(v)
        total = np.float32(math.fsum(parts)) if False else np.float32(sum(parts))
        tag = "MATCH" if total.view(np.uint32) == want.view(np.uint32) else ""
        print(f"{word}[{dim}] f64parts k={k}: {total!r} bits {total.view(np.uint32):08x} {tag}")

    # pairwise tree sum with fma
    def tree(vals):
        if len(vals) == 1:
            return np.float64(vals[0])
        mid = len(vals) // 2
        return np.float64(tree(vals[:mid])) + np.float64(tree(vals[mid:]))
    t = np.float32(np.float64(scale) * tree(vals) + 0.0)
    tag = "MATCH" if t.view(np.uint32) == want.view(np.uint32) else ""
    print(f"{word}[{dim}] treefma: {t!r} bits {t.view(np.uint32):08x} {tag}")
