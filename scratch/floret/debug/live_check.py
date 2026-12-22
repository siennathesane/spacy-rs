import json, struct
import numpy as np
import spacy, fi_core_news_md

probe = json.load(open("/Users/sienna/Development/spacy-rs/scratch/floret/fi_probe.json"))
nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors

def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

word = "kirjat"
live = vecs[word]
stored = np.array(probe["lookups"][word]["vector"], dtype=np.float32)
d = np.where(live != stored)[0]
print("live vs stored differing dims:", d[:10], "count:", len(d))
for dim in d[:4]:
    print(f"   dim {dim}: live {live[dim]!r} ({bits(live[dim]):08x}) stored {stored[dim]!r} ({bits(stored[dim]):08x})")
# rows used by live getitem vs my rows_for
key = nlp.vocab.strings.add(word)
unique = ("kirjat",)
print("rows_for == python internals:", rows_for(word) ==
      [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)])
# what does get_batch produce for the batch the probe used?
probe_batch = probe["facts"]["batch"]
kb = probe_batch["keys"]
bv = vecs.get_batch(kb)
bw = np.array(probe_batch["vectors"], dtype=np.float32)
db = np.where(bv != bw)
print("batch live vs stored differing cells:", len(db[0]))
