"""EditTree differential fixture generator (Python ground truth).

Builds EditTrees over (form, lemma) pairs harvested from en_core_web_md's
rule lemmatizer on real texts (+ synthetic edge-case pairs), serializes them
exactly like a trained package (`EditTrees.to_bytes` msgpack), and replays:

  * apply() over probe forms for EVERY tree id (incl. the inapplicable
    ValueError -> None path)
  * scores2guesses for top_k == 1, top_k == 3 (retry loop) and the
    top_k > 20 guardrail, with synthetic score rows that put an INAPPLICABLE
    tree at argmax first
  * set_annotations with backoff="orth", overwrite False/True, guesses
    containing -1 (unset lemma tokens receive the backoff = token text)

  .venv/bin/python -I scratch/edit_tree/dump_edittree_fixtures.py \
      <en_core_web_md-dir> <out-fixture-dir>
"""
import base64
import json
import os
import sys

import numpy as np
import srsly
import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

from spacy.pipeline._edit_tree_internals.edit_trees import EditTrees  # noqa: E402
from spacy.pipeline.edit_tree_lemmatizer import EditTreeLemmatizer  # noqa: E402
from spacy.tokens import Doc  # noqa: E402
from spacy.vocab import Vocab  # noqa: E402

MD = sys.argv[1]
OUT = sys.argv[2]

TEXTS = [
    "Hello world.",
    "",
    "   ",
    "a\n\nb\n\t c",
    "The quick brown fox jumps over the lazy dog.\n\nSecond paragraph with a "
    "URL: https://example.com/path?q=1 and an email test@example.com.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "I can't believe it's not butter! Y'all won't regret it.",
    "Apple is looking at buying U.K. startup for $1 billion. Steve Jobs said: "
    "\"I'm very excited about this deal!\" The deal, which was signed on Jan. 27, "
    "2024, will close by March in San Francisco. Dr. Smith and Ms. Johnson don't "
    "believe it'll cost $3.50 more; they're wrong, aren't they?",
    "\u00a0 NBSP and\u00a0tight\u00a0spaces ,,, \n broken",
    "emoji \U0001F600 test and CJK \u4e2d\u6587\u6d4b\u8bd5 and Russian \u0442\u0435\u0441\u0442",
    "one",
    "(parenthetical) [bracketed] {braced} 'quoted' \"dq\" \u2018sq\u2019",
    # extra real prose to push the corpus well past 200 tokens and cover
    # inflection-rich pairs
    "The cats were running quickly towards the mice that had been hiding in "
    "the boxes for several days, studying their surroundings carefully.",
    "Studies have shown that companies' strategies, analyses and reports are "
    "often written by consultants who specialize in optimizing efficiencies.",
]

# Synthetic (form, lemma) pairs hitting structural edge cases: substitution
# nodes (no common subsequence), the empty/empty special case, nested match
# nodes, unicode, repeated pairs (dedup via the tree map).
SYNTH_PAIRS = [
    ("", ""),
    ("a", "b"),
    ("abc", "xyz"),
    ("cat", "cats"),
    ("cats", "cat"),
    ("run", "ran"),
    ("running", "run"),
    ("gegooid", "gooien"),
    ("\u00e9t\u00e9", "\u00e9t\u00e9s"),
    ("\u4e2d\u6587", "\u4e2d\u6587"),
    ("\u0442\u0435\u0441\u0442", "\u0442\u0435\u0441\u0442\u044b"),
    ("x", "x"),
    ("xy", "yx"),
    ("abab", "ab"),
    ("aa", "aaa"),
    ("aaa", "aa"),
    ("cat", "cats"),  # duplicate of an earlier pair (dedup)
    (" ", " "),
]

# Extra probe forms for apply() (beyond the corpus forms).
PROBE_FORMS = ["", "zz", "a", "xyz", "cats", "running", "XYZQ", "\u4e2d\u6587"]

# ---------------------------------------------------------------- corpus

nlp = spacy.load(MD)
doc_pairs = []  # (text, lemma) over real md output, in doc order
doc_tokens = []  # per-doc token view for set_annotations replay
for text in TEXTS:
    doc = nlp(text)
    if len(doc) == 0:
        continue
    toks = []
    for tok in doc:
        doc_pairs.append((tok.text, tok.lemma_))
        toks.append({"text": tok.text, "space": tok.whitespace_ != ""})
    doc_tokens.append(toks)

all_pairs = doc_pairs + SYNTH_PAIRS
assert len(doc_pairs) >= 200, f"need 200+ real-text tokens, got {len(doc_pairs)}"

# ------------------------------------------------- trees + labels (labels flow)

vocab = Vocab()
trees = EditTrees(vocab.strings)
tree2label = {}
labels = []


def pair2label(form, lemma):
    tree_id = trees.add(form, lemma)
    if tree_id not in tree2label:
        tree2label[tree_id] = len(labels)
        labels.append(tree_id)
    return tree2label[tree_id]


token_labels = [pair2label(form, lemma) for form, lemma in all_pairs]

# label_data-style resolved node dicts (debug view; also exercised for the
# serialization equivalence check)
label_data = {
    "trees": [
        {
            **tree,
            **({"orig": vocab.strings[tree["orig"]]} if "orig" in tree else {}),
            **({"subst": vocab.strings[tree["subst"]]} if "subst" in tree else {}),
        }
        for tree in (trees[i] for i in range(len(trees)))
    ],
    "labels": tuple(labels),
}

# ------------------------------------------------------------- apply() replay

apply_cases = []
probe_forms = PROBE_FORMS + sorted({form for form, _ in all_pairs})
for tree_id in range(len(trees)):
    for form in probe_forms:
        out = trees.apply(tree_id, form)
        apply_cases.append(
            {"tree_id": tree_id, "form": form, "out": out}  # None -> null
        )

# ------------------------------------------------- scores2guesses (top_k paths)

# The component instance is only a carrier for cfg/trees/top_k; the private
# scores2guesses helpers never touch the model.
lem = EditTreeLemmatizer(vocab, model=None, backoff="orth", top_k=1)
lem.trees = trees
lem.cfg["labels"] = labels
lem.tree2label = tree2label

rng = np.random.default_rng(42)
n_labels = len(labels)


def synthetic_scores(doc_token_texts):
    """Score rows: an INAPPLICABLE tree at argmax for ~half the tokens, the
    true tree second (retry finds it for top_k > 1; top_k == 1 falls back to
    -1). Otherwise the true tree at argmax directly."""
    scores = rng.random((len(doc_token_texts), n_labels)).astype("float32") * 0.5
    for i, text in enumerate(doc_token_texts):
        true_label = token_labels[i]
        if i % 2 == 0:
            wrong = None
            for cand in range(n_labels):
                if cand != true_label and trees.apply(labels[cand], text) is None:
                    wrong = cand
                    break
            if wrong is not None:
                scores[i, wrong] = 2.0
                scores[i, true_label] = 1.0
                continue
        scores[i, true_label] = 2.0
    return scores


guess_cases = []

doc_lens = [len(toks) for toks in doc_tokens]
flat_texts = [t["text"] for toks in doc_tokens for t in toks]


def make_docs():
    return [
        Doc(vocab, words=[t["text"] for t in toks], spaces=[t["space"] for t in toks])
        for toks in doc_tokens
    ]


def split_scores(scores):
    out = []
    ofs = 0
    for n in doc_lens:
        out.append(scores[ofs : ofs + n])
        ofs += n
    return out


# top_k == 1
lem.top_k = 1
docs1 = make_docs()
scores1 = synthetic_scores(flat_texts)
guesses1_docs = lem._scores2guesses_top_k_equals_1(docs1, split_scores(scores1))

# top_k == 3 (retry loop)
lem.top_k = 3
docs3 = make_docs()
scores3 = synthetic_scores(flat_texts)
guesses3_docs = lem._scores2guesses_top_k_greater_1(docs3, split_scores(scores3))

# top_k == 25 > guardrail 20 (argsort path)
lem.top_k = 25
docs25 = make_docs()
scores25 = synthetic_scores(flat_texts)
guesses25_docs = lem._scores2guesses_top_k_guardrail(docs25, split_scores(scores25))

for case, scores, guesses in (
    ("equals_1", scores1, guesses1_docs),
    ("greater_1", scores3, guesses3_docs),
    ("guardrail", scores25, guesses25_docs),
):
    guess_cases.append(
        {
            "case": case,
            "doc_lens": doc_lens,
            "scores": scores.tolist(),
            "guesses": [[int(g) for g in doc_guesses] for doc_guesses in guesses],
        }
    )

# ------------------------------------------------------------ set_annotations

# run set_annotations over fresh docs with the top_k=1 guesses (which carry
# -1 entries -> the backoff path)
set_cases = []


def run_set(overwrite, backoff, guesses_docs, preset=None):
    docs = [Doc(vocab, words=[t["text"] for t in toks], spaces=[t["space"] for t in toks]) for toks in doc_tokens]
    if preset is not None:
        # preset lemmas: visible only when overwrite=False (they survive)
        for doc, pv in zip(docs, preset):
            for tok, lemma in zip(doc, pv):
                tok.lemma = vocab.strings.add(lemma)
    lem.overwrite = overwrite
    lem.backoff = backoff
    lem.set_annotations(docs, list(guesses_docs))
    return {
        "overwrite": overwrite,
        "backoff": backoff,
        "guesses": [[int(g) for g in doc_guesses] for doc_guesses in guesses_docs],
        "lemmas": [[tok.lemma_ for tok in doc] for doc in docs],
    }


# 1: fresh docs, guesses with -1 -> backoff orth (= token text)
set_cases.append(run_set(False, "orth", guesses1_docs))
# 2: docs preset with a sentinel lemma, guesses all -1, overwrite=False ->
#    the sentinel survives (the -1 backoff never applies)
preset = [["<PRESET>"] * len(toks) for toks in doc_tokens]
all_minus1 = [[-1] * len(toks) for toks in doc_tokens]
set_cases.append(run_set(False, "orth", all_minus1, preset=preset))
# 3: same, overwrite=True -> everything becomes the backoff (token text)
set_cases.append(run_set(True, "orth", all_minus1, preset=preset))
# 4: backoff None: -1 guesses leave the lemma unset ("")
set_cases.append(run_set(False, None, guesses1_docs))

# -------------------------------------------------------------- dump fixture

strings = sorted(vocab.strings)  # preimages for every hash in the trees
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "edit_tree_trees.msgpack"), "wb") as f:
    f.write(trees.to_bytes())

fixture = {
    "spacy_version": spacy.__version__,
    "n_trees": len(trees),
    "labels": labels,
    "strings": strings,
    "docs": doc_tokens,
    "token_pairs": [
        {"text": form, "lemma": lemma, "label": label}
        for (form, lemma), label in zip(all_pairs, token_labels)
    ],
    "label_data_trees": label_data["trees"],
    "apply_cases": apply_cases,
    "guess_cases": guess_cases,
    "set_cases": set_cases,
}
with open(os.path.join(OUT, "edit_tree_fixture.json"), "w") as f:
    json.dump(fixture, f)

# serialization sanity: to_bytes -> from_bytes round trip must preserve apply
rt = EditTrees(vocab.strings).from_bytes(trees.to_bytes())
for case in apply_cases[:200]:
    assert rt.apply(case["tree_id"], case["form"]) == trees.apply(case["tree_id"], case["form"])

print(f"trees={len(trees)} labels={len(labels)} pairs={len(all_pairs)} "
      f"apply_cases={len(apply_cases)} guess_cases={len(guess_cases)} "
      f"set_cases={len(set_cases)}")
