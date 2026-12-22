"""Builds real trained spancat / spancat_singlelabel / span_finder packages
with tiny models over md-harvested gold spans, dumps each as a committed
fixture package dir, and records Python's predict output (candidate spans +
scores + final doc.spans) for replay by the Rust differential tests.

  .venv/bin/python -I scratch/spans/dump_spancat_pkg.py <md-dir> <out-dir>

Writes under <out-dir>:
  spancat_multilabel_pkg/  + spancat_multilabel_expected.json
  spancat_single_pkg/      + spancat_single_expected.json
  span_finder_pkg/         + span_finder_expected.json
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

MD = sys.argv[1]
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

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

# Probe corpus for the differential replay (includes edge docs: empty,
# single-token shorter than the smallest ngram... ngram sizes are [1,2,3] so
# a 1-token doc still yields candidates; the empty doc yields none).
PROBE_TEXTS = [
    "Hello world.",
    "",
    "a",
    "The quick brown fox jumps over the lazy dog.",
    "Apple is looking at buying U.K. startup for $1 billion.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "Dr. Smith and Ms. Johnson don't believe it'll cost $3.50 more.",
    "one two three",
]

LABELS = ["DISEASE", "SYMPTOM", "TREATMENT"]

# gold span token ranges per text index (chosen inside md's tokenization)
GOLD_SPANS = {
    0: [(0, 2, "DISEASE")],
    1: [(1, 4, "SYMPTOM"), (4, 6, "TREATMENT")],
    2: [(0, 2, "TREATMENT"), (5, 8, "DISEASE")],
    3: [(3, 5, "SYMPTOM")],
    4: [(0, 2, "DISEASE"), (4, 7, "TREATMENT")],
    5: [(2, 5, "SYMPTOM")],
    6: [(0, 3, "TREATMENT")],
    7: [(1, 3, "DISEASE")],
}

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


def gold_docs(nlp):
    # NOTE: gold docs live on the BLANK nlp's vocab (labels must be in the
    # same StringStore as the predicted docs; tokenizer rules are identical
    # to md's, so the token ranges hold).
    docs = []
    for i, text in enumerate(TEXTS):
        doc = nlp.make_doc(text)
        if len(doc) == 0:
            continue
        for (s, e, label) in GOLD_SPANS.get(i, []):
            e = min(e, len(doc))
            if s >= e:
                continue
            doc.spans.setdefault("sc").append(
                spacy.tokens.Span(doc, s, e, label=label)
            )
        docs.append(doc)
    return docs


def make_examples(nlp, golds):
    for gold in golds:
        yield Example(nlp.make_doc(gold.text), gold)


def train_pipe(factory, config, steps):
    fix_random_seed(0)
    nlp = spacy.blank("en")
    pipe = nlp.add_pipe(factory, config=config)
    golds = gold_docs(nlp)
    pipe.initialize(lambda: make_examples(nlp, golds), nlp=nlp)
    from thinc.api import Adam  # noqa: E402

    optimizer = Adam(0.001)
    examples = list(make_examples(nlp, golds))
    for _ in range(steps):
        losses = {}
        pipe.update(examples, sgd=optimizer, losses=losses)
    return nlp, pipe


def probe_entry(nlp, pipe, probe_factory=None):
    """Dump candidates + raw scores + final doc.spans for the probe texts."""
    blank = spacy.blank("en")
    docs = [blank.make_doc(t) for t in PROBE_TEXTS]
    if probe_factory is None:
        indices, scores = pipe.predict(docs)
    else:
        indices, scores = probe_factory(docs)
    entry = {"docs": []}
    offset = 0
    for i, doc in enumerate(docs):
        n = int(indices.lengths[i])
        doc_scores = scores[offset : offset + n]
        offset += n
        cands = [[int(c[0]), int(c[1])] for c in indices[i].dataXd]
        entry["docs"].append(
            {
                "text": doc.text,
                "n_tokens": len(doc),
                "candidates": cands,
                "scores": [float(x) for x in np.asarray(doc_scores, dtype=np.float32).ravel()],
            }
        )
    # component-set annotations (set_annotations mutates the docs)
    if probe_factory is None:
        pipe.set_annotations(docs, (indices, scores))
    else:
        pipe.set_annotations(docs, (indices, scores))
    groups = []
    for doc_entry, doc in zip(entry["docs"], docs):
        group = doc.spans.get(pipe.key if hasattr(pipe, "key") else pipe.cfg["spans_key"], None)
        if group is None:
            groups.append(None)
            continue
        attrs_scores = group.attrs.get("scores", None)
        groups.append(
            {
                "name": group.name,
                "spans": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "label": s.label_,
                        "id": s.id_,
                        "kb_id": s.kb_id_,
                        "start_char": s.start_char,
                        "end_char": s.end_char,
                    }
                    for s in group
                ],
                "attrs_scores": None
                if attrs_scores is None
                else [float(x) for x in np.asarray(attrs_scores, dtype=np.float32).ravel()],
                "attrs_scores_shape": None
                if attrs_scores is None
                else list(np.asarray(attrs_scores).shape),
            }
        )
    entry["groups"] = groups
    entry["labels"] = list(pipe.labels)
    entry["cfg"] = {
        "spans_key": pipe.cfg["spans_key"],
        "threshold": pipe.cfg["threshold"],
        "max_positive": pipe.cfg["max_positive"],
        "allow_overlap": pipe.cfg.get("allow_overlap", True)
        if isinstance(pipe.cfg, dict)
        else True,
    }
    return entry


def dump(nlp, pipe, pkg_name, json_name, extra=None):
    pkg_dir = OUT / pkg_name
    nlp.to_disk(str(pkg_dir))
    # reload from disk for the replay state
    nlp2 = spacy.load(str(pkg_dir))
    pipe2 = nlp2.get_pipe(nlp.pipeline[0][0])
    entry = probe_entry(nlp2, pipe2)
    entry["spacy_version"] = spacy.__version__
    if extra:
        entry.update(extra)
    with open(OUT / json_name, "w") as f:
        json.dump(entry, f, indent=1)
    print(f"{pkg_name}: labels={entry['labels']} cfg={entry['cfg']}")
    nz = sum(1 for d in entry["docs"] if d["scores"])
    print(f"  docs with candidates: {nz}/{len(entry['docs'])}")


# --- 1. multilabel spancat (the default "spancat" factory) -------------------
spancat_cfg = {
    "spans_key": "sc",
    "threshold": 0.5,
    "max_positive": None,
    "model": {
        "@architectures": "spacy.SpanCategorizer.v1",
        "scorer": {"@layers": "spacy.LinearLogistic.v1"},
        "reducer": {
            "@layers": "spacy.mean_max_reducer.v1",
            "hidden_size": 16,
        },
        "tok2vec": TOK2VEC_CFG,
    },
    "suggester": {"@misc": "spacy.ngram_suggester.v1", "sizes": [1, 2, 3]},
}
nlp, pipe = train_pipe("spancat", spancat_cfg, steps=40)
probe_docs = [spacy.blank("en").make_doc(t) for t in PROBE_TEXTS[:3]]
_, s = pipe.predict(probe_docs)
assert float(np.asarray(s).std()) > 1e-4, "degenerate spancat scores"
dump(nlp, pipe, "spancat_multilabel_pkg", "spancat_multilabel_expected.json")

# --- 2. single-label spancat (greedy overlap resolution) --------------------
single_cfg = {
    "spans_key": "sc",
    "negative_weight": 1.0,
    "allow_overlap": False,
    "model": {
        "@architectures": "spacy.SpanCategorizer.v1",
        "scorer": {"@layers": "Softmax.v2"},
        "reducer": {
            "@layers": "spacy.mean_max_reducer.v1",
            "hidden_size": 16,
        },
        "tok2vec": TOK2VEC_CFG,
    },
    "suggester": {"@misc": "spacy.ngram_suggester.v1", "sizes": [1, 2, 3, 4]},
}
nlp, pipe = train_pipe("spancat_singlelabel", single_cfg, steps=40)
probe_docs = [spacy.blank("en").make_doc(t) for t in PROBE_TEXTS[:3]]
_, s = pipe.predict(probe_docs)
assert float(np.asarray(s).std()) > 1e-4, "degenerate singlelabel scores"
dump(nlp, pipe, "spancat_single_pkg", "spancat_single_expected.json")

# --- 3. span finder ----------------------------------------------------------
finder_cfg = {
    "spans_key": "sc",
    "threshold": 0.5,
    "max_length": 25,
    "min_length": None,
    "model": {
        "@architectures": "spacy.SpanFinder.v1",
        "scorer": {"@layers": "spacy.LinearLogistic.v1", "nO": 2},
        "tok2vec": TOK2VEC_CFG,
    },
}
fix_random_seed(0)
nlp = spacy.blank("en")
pipe = nlp.add_pipe("span_finder", config=finder_cfg)
golds = gold_docs(nlp)
pipe.initialize(lambda: make_examples(nlp, golds), nlp=nlp)
from thinc.api import Adam  # noqa: E402

optimizer = Adam(0.001)
examples = list(make_examples(nlp, golds))
for _ in range(40):
    losses = {}
    pipe.update(examples, sgd=optimizer, losses=losses)
probe_docs = [spacy.blank("en").make_doc(t) for t in PROBE_TEXTS[:3]]
s = pipe.predict(probe_docs)
assert float(np.asarray(s).std()) > 1e-4, "degenerate finder scores"

pkg_dir = OUT / "span_finder_pkg"
nlp.to_disk(str(pkg_dir))
nlp2 = spacy.load(str(pkg_dir))
pipe2 = nlp2.get_pipe(nlp.pipeline[0][0])
entry = {"spacy_version": spacy.__version__, "docs": []}
blank = spacy.blank("en")
docs = [blank.make_doc(t) for t in PROBE_TEXTS]
scores = pipe2.predict(docs)
offset = 0
groups = []
for doc in docs:
    doc_scores = scores[offset : offset + len(doc)]
    offset += len(doc)
    entry["docs"].append(
        {
            "text": doc.text,
            "n_tokens": len(doc),
            "scores": [float(x) for x in np.asarray(doc_scores, dtype=np.float32).ravel()],
        }
    )
pipe2.set_annotations(docs, scores)
for doc in docs:
    group = doc.spans.get("sc", None)
    groups.append(
        None
        if group is None
        else {
            "name": group.name,
            "spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "label": s.label_,
                    "id": s.id_,
                    "kb_id": s.kb_id_,
                    "start_char": s.start_char,
                    "end_char": s.end_char,
                }
                for s in group
            ],
            "attrs_scores": None,
            "attrs_scores_shape": None,
        }
    )
entry["groups"] = groups
entry["labels"] = []
entry["cfg"] = {
    "spans_key": pipe2.cfg["spans_key"],
    "threshold": pipe2.cfg["threshold"],
    "max_length": pipe2.cfg["max_length"],
    "min_length": pipe2.cfg["min_length"],
}
with open(OUT / "span_finder_expected.json", "w") as f:
    json.dump(entry, f, indent=1)
print(f"span_finder_pkg: cfg={entry['cfg']}")
print("done")
