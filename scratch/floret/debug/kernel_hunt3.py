# Scan f32 scales for sequential-fma accumulation to hit thinc's exact bits.
import json, struct
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def fma_seq(vals, s):
    acc = np.float32(0)
    for v in vals:
        acc = np.float32(np.float64(s) * np.float64(v) + np.float64(acc))
    return acc

def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]

for word, dim, want_bits in [("Suomenlahti", 75, 0x3a0441cc), ("kirjat", 90, 0x38bcb92d)]:
    vals = [vecs.data[r, dim] for r in rows_for(word)]
    n = len(vals)
    want = np.float32(probe["lookups"][word]["vector"][dim])
    s0 = np.float32(np.float64(1.0) / np.float64(n))
    found = []
    # scan +-3 ulps around s0 and also float-division scale
    s = np.float32(s0)
    for k in range(-3, 4):
        sk = np.float32(np.float64(s) + k * np.spacing(np.float64(s)))
        r = fma_seq(vals, sk)
        if bits(r) == want_bits:
            found.append((k, float(sk)))
    # also plain muladd with each scale
    for k in range(-1, 2):
        sk = np.float32(np.float64(s) + k * np.spacing(np.float64(s)))
        acc = np.float32(0)
        for v in vals:
            acc = np.float32(acc + np.float32(sk * v))
        if bits(acc) == want_bits:
            found.append(("muladd", k, float(sk)))
    print(word, dim, "n=", n, "scale=", float(s0), "matches:", found)
    # does fma_seq(s0) reproduce the RUST fma bits? (sanity)
    print("   fma_seq(s0):", bits(fma_seq(vals, s0)), "rust was", hex(0x3a0441cd if dim == 75 else 0x38bcb932))
    # try: is want reachable by swapping two adjacent rows (order hypothesis)?
    import itertools
    hit = None
    for i in range(len(vals) - 1):
        v2 = vals.copy()
        v2[i], v2[i + 1] = v2[i + 1], v2[i]
        if bits(fma_seq(v2, s0)) == want_bits:
            hit = i
            break
    print("   adjacent-swap hit:", hit)
