"""Parity harness: run the Rust CLI and Python spaCy over the same text and
diff the JSON. Usage (once the tokenizer + nn crates land):

  .venv/bin/python -I parity.py en_core_web_sm-3.8.0-dir "Some text" > py.json
  cargo run -p spacy -- <model-dir> "Some text" > rs.json
  diff py.json rs.json

The Rust CLI output mirrors this script's schema (see crates/spacy/src/main.rs
module docs); key names follow Doc.to_json conventions.
"""
import json
import sys

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

MODEL = sys.argv[1] if len(sys.argv) > 1 else ""
TEXT = sys.argv[2] if len(sys.argv) > 2 else sys.stdin.read()

nlp = spacy.load(MODEL) if MODEL else spacy.load("en_core_web_sm")
doc = nlp(TEXT)

# Docs without sentence boundaries raise E030 in doc.sents (NER-only
# packages like xx_ent_wiki_sm); Doc.to_json omits the key in that case and
# so does the Rust CLI — mirror it here.
try:
    sents = [{"start": s.start_char, "end": s.end_char} for s in doc.sents]
except (NotImplementedError, ValueError):
    sents = None

out = {
    "text": doc.text,
    "tokens": [],
    "ents": [
        {"start": e.start_char, "end": e.end_char, "label": e.label_} for e in doc.ents
    ],
    "cats": dict(doc.cats),
}
if sents is not None:
    out["sents"] = sents
for i, t in enumerate(doc):
    out["tokens"].append({
        "i": i,
        "text": t.text,
        "text_with_ws": t.text_with_ws,
        "whitespace_": t.whitespace_,
        "start": t.idx,
        "end": t.idx + len(t.text),
        "tag_": t.tag_,
        "pos_": t.pos_,
        "lemma_": t.lemma_,
        "morph_": str(t.morph),
        "dep_": t.dep_,
        "head": t.head.i,
        "is_sent_start": t.is_sent_start,
        "ent_iob_": t.ent_iob_,
        "ent_type_": t.ent_type_,
    })
print(json.dumps(out, indent=1, ensure_ascii=False))
