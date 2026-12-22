# Which fi probe words/dims differ from a pure-Python re-implementation of
# the Rust algorithm? Python can't do per-element f32 fma, so instead dump
# the inputs thinc used: for each word, the ngram rows; then compute
# (a) mul+add emulation and (b) compare vs thinc output from fi_probe.json.
import json, pathlib
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

def muladd(word):
    rows = rows_for(word)
    scale = np.float32(1.0 / len(rows))
    acc = np.zeros(300, dtype=np.float32)
    for r in rows:
        acc += scale * vecs.data[r]
    return acc

def f64(word):
    rows = rows_for(word)
    acc = np.zeros(300, dtype=np.float64)
    for r in rows:
        acc += vecs.data[r].astype(np.float64)
    return (acc / len(rows)).astype(np.float32)

worst = []
for w, l in probe["lookups"].items():
    want = np.array(l["vector"], dtype=np.float32)
    d1 = np.abs(muladd(w).astype(np.float64) - want.astype(np.float64))
    d2 = np.abs(f64(w).astype(np.float64) - want.astype(np.float64))
    worst.append((float(d1.max()), float(d2.max()), w, int(d1.argmax()), len(rows_for(w))))
worst.sort(reverse=True)
print("muladd_max | f64_max | word | argmax | n_rows")
for row in worst[:12]:
    print(f"{row[0]:.3e} | {row[1]:.3e} | {row[2]} | {row[3]} | {row[4]}")
