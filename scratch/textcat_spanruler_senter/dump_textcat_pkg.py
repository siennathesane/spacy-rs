"""Builds real trained textcat / textcat_multilabel packages of every
serialized architecture and dumps each as a committed fixture package dir
plus Python's predict output (labels + doc.cats) for replay by the Rust
differential tests.

  .venv/bin/python -I scratch/textcat_spanruler_senter/dump_textcat_pkg.py \
      crates/spacy-pipeline/tests/fixtures

Architectures (spacy/ml/models/textcat.py, v3.8.21):
  bow3_softmax    TextCatBOW.v3  length=1000 (rounds up to 1024),
                  exclusive_classes -> softmax_activation
  bow3_logistic   TextCatBOW.v3  exclusive_classes=False -> logistic
  bow2_multilabel TextCatBOW.v2  ngram_size=2, multilabel (SparseLinear.v1
                  indexing; W is nO*2**18 f32 — this fixture is inherently
                  ~2MB, the only one over the 1MB guideline)
  bow_noout       TextCatBOW.v3  no_output_layer=True (raw sparse scores)
  cnn_exclusive   TextCatCNN.v2  (reduce_mean + resizable(softmax))
  cnn_multilabel  TextCatCNN.v2  multilabel (resizable(linear) >> logistic)
  ensemble        TextCatEnsemble.v2 (BOW.v3 linear_model length=1000 +
                  tok2vec >> ParametricAttention.v1 >> reduce_sum >>
                  residual(maxout >> layernorm) >> Softmax)
  reduce          TextCatReduce.v1 (reduce_last|reduce_mean concat)
  para_attn       TextCatParametricAttention.v1 (key_transform=Gelu)
"""
import json
import sys
from pathlib import Path

import numpy as np
import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

from spacy.training import Example  # noqa: E402
from spacy.util import fix_random_seed  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = [
    ("The service was terrible and slow.", {"NEGATIVE": 1.0}),
    ("I hate this product, it broke immediately.", {"NEGATIVE": 1.0}),
    ("Absolutely fantastic, I love it!", {"POSITIVE": 1.0}),
    ("Great value and wonderful quality.", {"POSITIVE": 1.0}),
    ("This is the best purchase I have made.", {"POSITIVE": 1.0}),
    ("Terrible customer support, never again.", {"NEGATIVE": 1.0}),
    ("The food was disgusting and cold.", {"NEGATIVE": 1.0}),
    ("Delicious meal and friendly staff.", {"POSITIVE": 1.0}),
    ("An amazing experience overall.", {"POSITIVE": 1.0}),
    ("Awful, simply the worst.", {"NEGATIVE": 1.0}),
    ("I love everything about this place.", {"POSITIVE": 1.0}),
    ("Poorly made and disappointing.", {"NEGATIVE": 1.0}),
]

PROBE = [
    "I love this wonderful product.",
    "Terrible and slow service.",
    "",
    "a",
    "The quality is amazing, staff friendly.",
    "disappointing quality",
]

TOK2VEC_CFG = {
    "@architectures": "spacy.Tok2Vec.v2",
    "embed": {
        "@architectures": "spacy.MultiHashEmbed.v2",
        "width": 16,
        "rows": [500, 100, 250, 100],
        "attrs": ["NORM", "PREFIX", "SUFFIX", "SHAPE"],
        "include_static_vectors": False,
    },
    "encode": {
        "@architectures": "spacy.MaxoutWindowEncoder.v2",
        "width": 16,
        "window_size": 1,
        "maxout_pieces": 3,
        "depth": 1,
    },
}

HASHEMBED_CNN_CFG = {
    "@architectures": "spacy.HashEmbedCNN.v2",
    "pretrained_vectors": None,
    "width": 16,
    "depth": 2,
    "embed_size": 500,
    "window_size": 1,
    "maxout_pieces": 3,
    "subword_features": True,
}


def probe_texts(ngram_size, skip_empty):
    texts = PROBE if ngram_size <= 1 else [t for t in PROBE if t]
    if skip_empty:
        texts = [t for t in texts if t]
    return texts


def train(factory, model_cfg, steps=40, threshold=None):
    from thinc.api import Adam

    fix_random_seed(0)
    nlp = spacy.blank("en")
    cfg = {"model": model_cfg}
    if threshold is not None:
        cfg["threshold"] = threshold
    pipe = nlp.add_pipe(factory, config=cfg)
    examples = []
    for text, cats in TRAIN:
        gold = nlp.make_doc(text)
        ex = Example(gold, gold.copy())
        ex.reference.cats.update(cats)
        examples.append(ex)
    pipe.initialize(lambda: examples, nlp=nlp)
    optimizer = Adam(0.001)
    for _ in range(steps):
        losses = {}
        pipe.update(examples, sgd=optimizer, losses=losses)
    return nlp, pipe


def dump(name, factory, model_cfg, threshold=None, skip_empty=False):
    ngram_size = model_cfg.get("ngram_size", 1)
    texts = probe_texts(ngram_size, skip_empty)
    nlp, pipe = train(factory, model_cfg, threshold=threshold)
    pkg = OUT / f"{name}_pkg"
    nlp.to_disk(str(pkg))
    nlp2 = spacy.load(str(pkg))
    pipe2 = nlp2.get_pipe(nlp.pipeline[0][0])
    blank = spacy.blank("en")
    docs = [blank.make_doc(t) for t in texts]
    scores = pipe2.predict(docs)
    scores = np.asarray(scores)
    pipe2.set_annotations(docs, scores)
    docs_out = []
    for doc, text in zip(docs, texts):
        # end-to-end single-doc path (nlp(text)): Language.__call__ batches
        # one doc, so TextCategorizer.predict's all-empty shortcut applies
        # where the whole batch is empty — record BOTH views (batch cats are
        # the model-level reference; pipe_cats is the pipeline ground truth)
        pipe_doc = nlp2(text)
        docs_out.append({
            "text": text,
            "n_tokens": len(doc),
            "cats": {k: float(v) for k, v in doc.cats.items()},
            "pipe_cats": {k: float(v) for k, v in pipe_doc.cats.items()},
        })
    entry = {
        "spacy_version": spacy.__version__,
        "labels": list(pipe2.labels),
        "threshold": float(threshold) if threshold is not None else None,
        "docs": docs_out,
    }
    with open(OUT / f"{name}_expected.json", "w") as f:
        json.dump(entry, f, indent=1)
    std = float(np.asarray(scores).std())
    assert std > 1e-3, f"degenerate scores for {name}: std={std}"
    print(f"{name}: labels={entry['labels']} score_std={std:.4f}")
    return pkg


BOW3_EXCLUSIVE = {
    "@architectures": "spacy.TextCatBOW.v3",
    "exclusive_classes": True,
    "length": 1000,
    "ngram_size": 1,
    "no_output_layer": False,
}
BOW3_LOGISTIC = {
    "@architectures": "spacy.TextCatBOW.v3",
    "exclusive_classes": False,
    "length": 1000,
    "ngram_size": 1,
    "no_output_layer": False,
}
BOW2 = {
    "@architectures": "spacy.TextCatBOW.v2",
    "exclusive_classes": False,
    "ngram_size": 2,
    "no_output_layer": False,
}
BOW_NOOUT = {
    "@architectures": "spacy.TextCatBOW.v3",
    "exclusive_classes": False,
    "length": 1000,
    "ngram_size": 1,
    "no_output_layer": True,
}
CNN = {
    "@architectures": "spacy.TextCatCNN.v2",
    "exclusive_classes": True,
    "tok2vec": HASHEMBED_CNN_CFG,
}
CNN_MULTI = {
    "@architectures": "spacy.TextCatCNN.v2",
    "exclusive_classes": False,
    "tok2vec": HASHEMBED_CNN_CFG,
}
ENSEMBLE = {
    "@architectures": "spacy.TextCatEnsemble.v2",
    "tok2vec": TOK2VEC_CFG,
    "linear_model": {
        "@architectures": "spacy.TextCatBOW.v3",
        "exclusive_classes": False,
        "length": 1000,
        "ngram_size": 1,
        "no_output_layer": True,
    },
}
REDUCE = {
    "@architectures": "spacy.TextCatReduce.v1",
    "exclusive_classes": True,
    "use_reduce_first": False,
    "use_reduce_last": True,
    "use_reduce_max": False,
    "use_reduce_mean": True,
    "tok2vec": HASHEMBED_CNN_CFG,
}
PARA = {
    "@architectures": "spacy.TextCatParametricAttention.v1",
    "tok2vec": TOK2VEC_CFG,
    "exclusive_classes": True,
}

dump("bow3_softmax", "textcat", BOW3_EXCLUSIVE)
dump("bow3_logistic", "textcat_multilabel", BOW3_LOGISTIC, threshold=0.5)
dump("bow2_multilabel", "textcat_multilabel", BOW2, threshold=0.5)
dump("bow_noout", "textcat_multilabel", BOW_NOOUT, threshold=0.5)
dump("cnn_exclusive", "textcat", CNN)
dump("cnn_multilabel", "textcat_multilabel", CNN_MULTI, threshold=0.5)
dump("ensemble", "textcat", ENSEMBLE)
dump("reduce", "textcat", REDUCE, skip_empty=True)
dump("para_attn", "textcat", PARA)
print("done")
