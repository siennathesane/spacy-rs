# Generates the core-2 differential fixtures for spacy-core against the
# installed spaCy v3.8.21 + en_core_web_sm 3.8.0:
#   - Doc.to_bytes payloads (parsed by en_core_web_sm: ents + parse, plus
#     unparsed Doc(words, spaces) cases for full byte comparison)
#   - DocBin containers (default attrs / custom attrs / store_user_data)
#   - noun_chunks ground truth
#   - extension attribute semantics trace
#
# Run: /Users/sienna/Development/spacy-rs/.venv/bin/python -I gen_fixtures.py

import json
import os

import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.tokens import Doc, Span, Token
from spacy.tokens.underscore import Underscore

OUT = "/Users/sienna/Development/spacy-rs/crates/spacy-core/tests/fixtures"
DOC_BYTES_DIR = os.path.join(OUT, "doc_bytes")
DOCBIN_DIR = os.path.join(OUT, "docbin")
os.makedirs(DOC_BYTES_DIR, exist_ok=True)
os.makedirs(DOCBIN_DIR, exist_ok=True)

nlp = spacy.load("en_core_web_sm")
assert nlp.meta["name"] == "core_web_sm", nlp.meta["name"]
assert nlp.meta["version"] == "3.8.0", nlp.meta["version"]


def json_value(v):
    if isinstance(v, tuple):
        return [json_value(x) for x in v]
    if isinstance(v, list):
        return [json_value(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return repr(v)


def dump_doc(doc):
    """Full accessor ground truth for a doc (token-level + doc-level)."""
    tokens = []
    for t in doc:
        tokens.append(
            {
                "text": t.text,
                "idx": t.idx,
                "tag": t.tag_,
                "pos": t.pos_,
                "lemma": t.lemma_,
                "morph": str(t.morph),
                "dep": t.dep_,
                "head": t.head.i,
                "left_edge": t.left_edge.i,
                "right_edge": t.right_edge.i,
                "ent_iob": t.ent_iob_,
                "ent_type": t.ent_type_,
                "ent_kb_id": t.ent_kb_id_,
                "norm": t.norm_,
                "is_sent_start": t.is_sent_start,
                "whitespace": t.whitespace_,
            }
        )
    def guarded(fn, *args):
        try:
            return fn(*args)
        except ValueError as e:
            # E030 (sents unset) / E029 (no dep parse) for unparsed docs:
            # record None, the Rust side asserts the error instead
            return None if "E0" in str(e) else None

    return {
        "text": doc.text,
        "tokens": tokens,
        "ents": [[e.start, e.end, e.label_] for e in doc.ents],
        "sents": guarded(lambda: [[s.start, s.end] for s in doc.sents]),
        "noun_chunks": guarded(lambda: [[c.start, c.end, c.label_] for c in doc.noun_chunks]),
        "cats": {k: float(v) for k, v in doc.cats.items()},
        "spans": {
            key: [[s.start, s.end, s.label_, s.start_char, s.end_char] for s in group]
            for key, group in doc.spans.items()
        },
        "has_unknown_spaces": doc.has_unknown_spaces,
    }


# ---------------------------------------------------------------------------
# 1. Doc.to_bytes fixtures (parsed + unparsed)
# ---------------------------------------------------------------------------

TEXTS = [
    "Apple is looking at buying U.K. startup for $1 billion.",
    "The quick brown fox jumps over the lazy dog.",
    "Autonomous cars shift insurance liability toward manufacturers.",
    "Google and Microsoft are competing in the cloud computing market.",
    "Bob, Alice and Carol met Dave and Eve in Paris last week.",
    "The CEO of Apple, Tim Cook, announced the new iPhone in Cupertino.",
    "I ate an apple with a fork and a knife.",
    "She sells seashells by the seashore.",
    "The decision by Judge Kaplan was welcomed by the plaintiffs.",
    "In 2023, over 1,000 people attended the conference in San Francisco.",
    "Email me at user@example.com or visit https://example.com for details.",
    "The cat sat on the mat and the dog slept under the table.",
    "students who study hard usually pass their exams",
    "Hello world! This is a second sentence. And a third one?",
    "café naïve — über emoji 🙂 test works.",
    "The report covers Q1 revenue, Q2 revenue, and projections for Q3.",
    "New York City mayor Eric Adams announced new housing proposals yesterday.",
    "It was the best of times, it was the worst of times.",
    "A",
    "",  # empty doc
    "Der Berg ist hoch und schön.",  # non-English text through the EN model
]

SPAN_GROUP_TEXTS = {0, 3, 5, 13}  # cases that get doc.spans groups attached
CATS = {2: {"QUALITY": 0.9, "SCORE": 0.1}}

cases = []
for i, text in enumerate(TEXTS):
    doc = nlp(text)
    if i in CATS:
        doc.cats = CATS[i]
    if i in SPAN_GROUP_TEXTS:
        doc.spans["groups"] = [
            Span(doc, 0, min(3, len(doc)), label="TEST_LABEL"),
            Span(doc, 0, 0, label="EMPTY_SPAN"),
        ]
        doc.spans["misc"] = [Span(doc, 1, min(2, len(doc)), label="MISC")]
    meta = dump_doc(doc)
    meta["case"] = i
    meta["mode"] = "parsed"
    with open(f"{DOC_BYTES_DIR}/case_{i:02d}.doc.bin", "wb") as f:
        f.write(doc.to_bytes())
    cases.append(meta)

# unparsed cases (Doc(vocab, words, spaces)): no tensor, so Python and Rust
# payloads can be compared field-by-field INCLUDING the tensor map.
UNPARSED = [
    (["Hi", "there", "!"], [True, True, False]),
    (["Don't", "stop", "me", "now"], [True, True, True, False]),
    (["北京", "ohio"], [False, False]),
]
j = 0
for words, spaces in UNPARSED:
    doc = Doc(nlp.vocab, words=words, spaces=spaces)
    meta = dump_doc(doc)
    meta["case"] = 100 + j
    meta["mode"] = "unparsed"
    meta["words"] = words
    meta["spaces"] = spaces
    with open(f"{DOC_BYTES_DIR}/case_{100 + j:02d}.doc.bin", "wb") as f:
        f.write(doc.to_bytes())
    cases.append(meta)
    j += 1

with open(f"{DOC_BYTES_DIR}/index.json", "w", encoding="utf8") as f:
    json.dump(
        {"model": "en_core_web_sm-3.8.0", "spacy": "3.8.21", "cases": cases},
        f,
        ensure_ascii=False,
        indent=1,
    )
print(f"wrote {len(cases)} doc byte cases")

# ---------------------------------------------------------------------------
# 2. DocBin fixtures
# ---------------------------------------------------------------------------


def dump_recovered(docs):
    return [dump_doc(d) for d in docs]


bin_docs = [nlp(t) for t in TEXTS[:14]]
bin_docs[0].cats = {"PET": 0.75}
for i in sorted(SPAN_GROUP_TEXTS):
    if i < len(bin_docs):
        bin_docs[i].spans["groups"] = [
            Span(bin_docs[i], 0, min(3, len(bin_docs[i])), label="TEST_LABEL")
        ]

db = spacy.tokens.DocBin(store_user_data=False)
for d in bin_docs:
    db.add(d)
db.to_disk(f"{DOCBIN_DIR}/default.spacy")
with open(f"{DOCBIN_DIR}/default.meta.json", "w", encoding="utf8") as f:
    json.dump(
        {
            "attrs": db.attrs,
            "version": db.version,
            "store_user_data": db.store_user_data,
            "docs": dump_recovered(db.get_docs(nlp.vocab)),
        },
        f,
        ensure_ascii=False,
        indent=1,
    )
print("wrote default.spacy:", len(db), "docs, attrs", db.attrs)

CUSTOM = ["ORTH", "LEMMA", "POS", "TAG", "DEP", "HEAD", "ENT_IOB", "ENT_TYPE"]
db2 = spacy.tokens.DocBin(attrs=CUSTOM, store_user_data=False)
for d in bin_docs[:6]:
    db2.add(d)
db2.to_disk(f"{DOCBIN_DIR}/custom.spacy")
with open(f"{DOCBIN_DIR}/custom.meta.json", "w", encoding="utf8") as f:
    json.dump(
        {
            "attrs": db2.attrs,
            "version": db2.version,
            "store_user_data": db2.store_user_data,
            "docs": dump_recovered(db2.get_docs(nlp.vocab)),
        },
        f,
        ensure_ascii=False,
        indent=1,
    )
print("wrote custom.spacy:", len(db2), "docs, attrs", db2.attrs)

# store_user_data=True with extension values
Underscore.doc_extensions.clear()
Underscore.token_extensions.clear()
Underscore.span_extensions.clear()
Doc.set_extension("doc_int", default=5, force=True)
Doc.set_extension("doc_mutable", default=[1, 2], force=True)
Token.set_extension("tok_str", default="tok", force=True)
Span.set_extension("span_lab", default="span", force=True)
ud_docs = [nlp(t) for t in TEXTS[14:18]]
for k, d in enumerate(ud_docs):
    d._.doc_int = 10 + k
    d._.doc_mutable.append(k)  # read creates the stored copy, append mutates it
    d[0]._.tok_str = f"first-{k}"
    d[1:4]._.span_lab = "S"
db3 = spacy.tokens.DocBin(store_user_data=True)
for d in ud_docs:
    db3.add(d)
db3.to_disk(f"{DOCBIN_DIR}/userdata.spacy")
recovered_ud = list(db3.get_docs(nlp.vocab))
with open(f"{DOCBIN_DIR}/userdata.meta.json", "w", encoding="utf8") as f:
    json.dump(
        {
            "attrs": db3.attrs,
            "version": db3.version,
            "store_user_data": db3.store_user_data,
            "docs": dump_recovered(recovered_ud),
            "user_data": [
                [[list(k), json_value(v)] for k, v in d.user_data.items()]
                for d in recovered_ud
            ],
        },
        f,
        ensure_ascii=False,
        indent=1,
    )
print("wrote userdata.spacy:", len(db3), "docs")
Underscore.doc_extensions.clear()
Underscore.token_extensions.clear()
Underscore.span_extensions.clear()

# ---------------------------------------------------------------------------
# 3. Extension semantics trace (op sequence -> observable outcomes)
# ---------------------------------------------------------------------------

Doc.set_extension("x", default=5)
Doc.set_extension("text_len", getter=lambda d: len(d.text))
Doc.set_extension("shout", method=lambda d, s: s.upper() + "!")
Doc.set_extension("mutable_ext", default=[1, 2, 3])


def store_setter(d, v):
    d.user_data[("._.", "store", None, None)] = str(v).upper()


Doc.set_extension(
    "store",
    getter=lambda d: d.user_data.get(("._.", "store", None, None), ""),
    setter=store_setter,
)
Token.set_extension("tdefault", default="TD")
Span.set_extension("slength", getter=lambda s: s.end - s.start)

trace = {
    "registration_order": list(Underscore.doc_extensions.keys()),
    "token_registration": list(Underscore.token_extensions.keys()),
    "span_registration": list(Underscore.span_extensions.keys()),
}
doc = nlp("Extension target sentence here.")
ops = []
ops.append(["read_default_x", doc._.x])
ops.append(["has_x", doc._.has("x")])
ops.append(["has_missing", doc._.has("nope")])
doc._.set("x", 42)
ops.append(["read_after_set", doc._.x])
ops.append(["getter", doc._.text_len])
ops.append(["method", doc._.shout("hey")])
ops.append(["mutable_first_read", doc._.mutable_ext])
ops.append(["mutable_user_data_after_read", [list(k) for k in doc.user_data.keys()]])
ops.append(["mutable_second_read", doc._.mutable_ext])
doc._.mutable_ext.append(4)
ops.append(["mutable_after_append", doc._.mutable_ext])
doc._.store = "abc"
ops.append(["setter_read", doc._.store])
ops.append(["user_data_keys_order", [[list(k)] for k in doc.user_data.keys()]])
ops.append(["user_data_values", [json_value(v) for v in doc.user_data.values()]])
ops.append(["token_default", doc[2]._.tdefault])
doc[2]._.set("tdefault", "custom")
ops.append(["token_custom", doc[2]._.tdefault])
ops.append(["token_other", doc[1]._.tdefault])
ops.append(["span_getter", doc[0:3]._.slength])
ext_x = Doc.get_extension("x")
ops.append(["get_extension_x", [json_value(v) for v in ext_x]])
trace["ops"] = ops

# remove_extension + error parity
Doc.remove_extension("x")
trace["x_after_remove"] = Doc.has_extension("x")
try:
    doc._.x
    trace["read_removed"] = "no-error"
except AttributeError as e:
    trace["read_removed"] = str(e).split("\n")[0]
try:
    Doc.set_extension("x", default=1)
    trace["readd_conflict"] = "no-error"
except ValueError as e:
    trace["readd_conflict"] = str(e).split("\n")[0]
Doc.set_extension("x", default=1, force=True)
trace["force_readd"] = doc._.x

with open(f"{OUT}/extensions.json", "w", encoding="utf8") as f:
    json.dump(trace, f, ensure_ascii=False, indent=1)
print("wrote extensions.json with", len(ops), "ops")
