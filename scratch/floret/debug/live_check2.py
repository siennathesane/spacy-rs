import json, struct
import numpy as np
import spacy, fi_core_news_md
from thinc.api import get_current_ops

nlp = spacy.load("fi_core_news_md")
vecs = nlp.vocab.vectors
ops = get_current_ops()

def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]

def rows_for(word):
    return [h % vecs.data.shape[0] for ng in vecs._get_ngrams(word) for h in vecs._get_ngram_hashes(ng)]

word = "kirjat"
live = vecs[word]
rows = rows_for(word)
X = vecs.data[rows]                       # the exact gather get_batch does
lengths = np.array([len(rows)], dtype=np.int32)
out = ops.reduce_mean(X, lengths)[0]
print("live vecs[word][90]:", bits(live[90]))
print("reduce_mean(gather)[90]:", bits(out[90]), "equal:", bits(live[90]) == bits(out[90]))
# also via get_batch directly
gb = vecs.get_batch([vecs.strings.add(word)])[0]
print("get_batch[key][90]:", bits(gb[90]), "equal to live:", bits(gb[90]) == bits(live[90]))
