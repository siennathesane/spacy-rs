"""Builds a real en trainable_lemmatizer package (EditTreeLemmatizer) with a
tiny Tagger.v2 model over md-harvested (form, lemma) pairs, dumps it as a
committed fixture package dir, and records Python's predict output (lemmas)
for replay by the Rust package-path test.

  .venv/bin/python -I scratch/edit_tree/dump_trainable_pkg.py \
      <md-dir> <out-package-dir> <out-expected.json>
"""
import json
import os
import sys

import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

from spacy.training import Example  # noqa: E402
from spacy.util import fix_random_seed  # noqa: E402

MD = sys.argv[1]
OUT_PKG = sys.argv[2]
OUT_JSON = sys.argv[3]

TEXTS = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog.",
    "Apple is looking at buying U.K. startup for $1 billion.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "I can't believe it's not butter! Y'all won't regret it.",
    "The cats were running quickly towards the mice that had been hiding.",
    "Studies have shown that companies' strategies are often optimized.",
    "Dr. Smith and Ms. Johnson don't believe it'll cost $3.50 more.",
]

MODEL_CFG = {
    "@architectures": "spacy.Tagger.v2",
    "nO": None,
    "normalize": False,
    "tok2vec": {
        "@architectures": "spacy.HashEmbedCNN.v2",
        "pretrained_vectors": None,
        "width": 16,
        "depth": 1,
        "embed_size": 500,
        "window_size": 1,
        "maxout_pieces": 2,
        "subword_features": True,
    },
}

fix_random_seed(0)

# gold docs: md's own output carries lemma annotations
md = spacy.load(MD)
gold_docs = []
for text in TEXTS:
    doc = md(text)
    if len(doc):
        gold_docs.append(doc)


def get_examples():
    for gold in gold_docs:
        predicted = spacy.blank("en").make_doc(gold.text)
        yield Example(predicted, gold)


nlp = spacy.blank("en")
lem = nlp.add_pipe(
    "trainable_lemmatizer",
    config={"model": MODEL_CFG, "min_tree_freq": 1},
)
assert type(lem).__name__ == "EditTreeLemmatizer", type(lem).__name__
lem.initialize(get_examples)
print("labels:", len(lem.labels), "trees:", len(lem.trees))

# a few update steps so the softmax weights are non-trivial (the freshly
# initialized Tagger.v2 output layer scores identically 0.0, which makes the
# differential degenerate); fix_random_seed(0) pins the init + shuffling
examples = list(get_examples())
from thinc.api import Adam  # noqa: E402

optimizer = Adam(0.001)
for step in range(60):
    losses = {}
    lem.update(examples, sgd=optimizer, losses=losses)
doc_probe = spacy.blank("en").make_doc(TEXTS[0])
probe = lem.model.predict([doc_probe])[0]
print("probe scores row0 range:", float(probe[0].min()), float(probe[0].max()))
assert probe.std() > 0, "training produced degenerate zero scores"

os.makedirs(OUT_PKG, exist_ok=True)
nlp.to_disk(OUT_PKG)

# Python ground truth over the packaged lemmatizer (reload from disk to be
# sure the replay covers the serialized state)
nlp2 = spacy.load(OUT_PKG)
lem2 = nlp2.get_pipe("trainable_lemmatizer")
expected = []
for text in TEXTS:
    doc = nlp2(text)
    expected.append(
        {
            "text": text,
            "words": [t.text for t in doc],
            "spaces": [bool(t.whitespace_) for t in doc],
            "lemmas": [t.lemma_ for t in doc],
            "tree_ids": None,  # filled below via a raw predict
        }
    )
# tree ids from predict on fresh docs (guesses as EditTreeLemmatizer sees them)
for entry in expected:
    doc = spacy.blank("en").make_doc(entry["text"])
    guesses = lem2.predict([doc])[0]
    entry["tree_ids"] = [int(g) for g in guesses]

out = {
    "spacy_version": spacy.__version__,
    "n_labels": len(lem2.labels),
    "n_trees": len(lem2.trees),
    "top_k": lem2.top_k,
    "backoff": lem2.backoff,
    "docs": expected,
}
with open(OUT_JSON, "w") as f:
    json.dump(out, f)
print("expected docs:", len(expected))
