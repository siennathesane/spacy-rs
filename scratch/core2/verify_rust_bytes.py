# Verifies the RUST-written payloads (scratch/core2/out/) against the
# Python ground truth (fixtures + the same accessor checks the Rust tests
# run). Run AFTER `cargo test -p spacy-core`:
#   .venv/bin/python -I verify_rust_bytes.py
#
# Checks, per doc case:
#   1. Rust Doc.to_bytes -> Python Doc(vocab).from_bytes -> every accessor
#      identical to the fixture ground truth.
#   2. msgpack payload equality vs the Python-written bytes modulo dict key
#      order and the (unordered) strings set: text/array_head/array_body/
#      sentiment/tensor/cats/spans/has_unknown_spaces byte-compared after
#      decode; "strings" compared as a set.
#   3. Rust DocBin.to_bytes -> Python DocBin().from_bytes -> get_docs ->
#      accessors identical to the DocBin fixture ground truth.

import json
import os
import sys

import spacy

assert spacy.__version__ == "3.8.21", spacy.__version__
import srsly
from spacy.tokens import Doc, DocBin as PyDocBin

FIX = "/Users/sienna/Development/spacy-rs/crates/spacy-core/tests/fixtures"
OUT = "/Users/sienna/Development/spacy-rs/scratch/core2/out"

nlp = spacy.load("en_core_web_sm")
vocab = nlp.vocab

failures = []
checked = 0


def dump_accessors(doc):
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
    return {
        "text": doc.text,
        "tokens": tokens,
        "ents": [[e.start, e.end, e.label_] for e in doc.ents],
        "sents": [[s.start, s.end] for s in doc.sents] if doc.has_annotation("SENT_START") else None,
        "noun_chunks": (
            [[c.start, c.end, c.label_] for c in doc.noun_chunks]
            if doc.has_annotation("DEP")
            else None
        ),
        "cats": {k: float(v) for k, v in doc.cats.items()},
        "spans": {
            key: [[s.start, s.end, s.label_, s.start_char, s.end_char] for s in group]
            for key, group in doc.spans.items()
        },
        "has_unknown_spaces": doc.has_unknown_spaces,
    }


def compare_doc(got, expected, label):
    """got: accessor dict from the Python-rebuilt Rust payload;
    expected: fixture meta. Normalizes the guarded None cases."""
    checked_fields = 0
    for key in ["text", "tokens", "ents", "cats", "spans", "has_unknown_spaces"]:
        if got[key] != expected[key]:
            failures.append(f"{label}: field '{key}' differs\n  got:  {got[key]}\n  want: {expected[key]}")
        checked_fields += 1
    for key in ["sents", "noun_chunks"]:
        exp = expected[key]
        if exp is None:
            continue  # error case: covered by the Rust test's is_err assert
        if got[key] != exp:
            failures.append(f"{label}: field '{key}' differs\n  got:  {got[key]}\n  want: {exp}")
        checked_fields += 1
    return checked_fields


def compare_payloads(rust_bytes, python_bytes, label, check_tensor):
    """msgpack-level equality modulo dict key order and strings set order."""
    ru = srsly.msgpack_loads(rust_bytes)
    py = srsly.msgpack_loads(python_bytes)
    keys = ["text", "array_head", "array_body", "sentiment", "cats", "spans", "has_unknown_spaces"]
    if check_tensor:
        keys.append("tensor")
    def eq(a, b):
        import numpy
        if isinstance(a, numpy.ndarray) or isinstance(b, numpy.ndarray):
            return numpy.array_equal(a, b)
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
        return a == b

    for key in keys:
        if not eq(ru.get(key), py.get(key)):
            failures.append(f"{label}: payload key '{key}' differs")
    ru_strings = sorted(ru.get("strings", []))
    py_strings = sorted(py.get("strings", []))
    if ru_strings != py_strings:
        failures.append(f"{label}: strings set differs: {ru_strings} vs {py_strings}")
    # srsly already decoded the nd-maps to numpy arrays: full elementwise
    # equality of the uint64 annotation matrix
    import numpy
    if not numpy.array_equal(ru["array_body"], py["array_body"]):
        failures.append(f"{label}: array_body payload differs")
    return len(keys) + 2


# ---------------------------------------------------------------------------
# 1. doc bytes: out/case_*.doc.bin
# ---------------------------------------------------------------------------

with open(f"{FIX}/doc_bytes/index.json", encoding="utf8") as f:
    index = json.load(f)

for case in index["cases"]:
    i = case["case"]
    name = f"case_{i}.doc.bin" if i >= 100 else f"case_{i:02}.doc.bin"
    out_path = f"{OUT}/{name}"
    if not os.path.exists(out_path):
        failures.append(f"{name}: missing from out/ (cargo test must run first)")
        continue
    with open(out_path, "rb") as f:
        rust_bytes = f.read()
    doc = Doc(vocab).from_bytes(rust_bytes)
    got = dump_accessors(doc)
    checked += compare_doc(got, case, f"doc {name}")
    check_tensor = case["mode"] == "unparsed"
    with open(f"{FIX}/doc_bytes/{name}", "rb") as f:
        python_bytes = f.read()
    checked += compare_payloads(rust_bytes, python_bytes, f"payload {name}", check_tensor)

# ---------------------------------------------------------------------------
# 2. DocBin containers: out/{name}.rust.spacy (+ default.rustbuilt.spacy)
# ---------------------------------------------------------------------------

for name in ["default", "custom", "userdata"]:
    out_path = f"{OUT}/{name}.rust.spacy"
    if not os.path.exists(out_path):
        failures.append(f"{name}.rust.spacy: missing from out/")
        continue
    with open(f"{FIX}/docbin/{name}.meta.json", encoding="utf8") as f:
        meta = json.load(f)
    with open(out_path, "rb") as f:
        rust_bytes = f.read()
    bin = PyDocBin().from_bytes(rust_bytes)
    if bin.attrs != meta["attrs"]:
        failures.append(f"{name}.rust.spacy: attrs differ: {bin.attrs} vs {meta['attrs']}")
    if bin.version != meta["version"]:
        failures.append(f"{name}.rust.spacy: version differs: {bin.version}")
    if meta["store_user_data"]:
        import srsly as _srsly
        if "user_data" not in _srsly.msgpack_loads(__import__("zlib").decompress(rust_bytes)):
            failures.append(f"{name}.rust.spacy: user_data missing from payload")
    docs = list(bin.get_docs(vocab))
    if len(docs) != len(meta["docs"]):
        failures.append(f"{name}.rust.spacy: doc count {len(docs)} != {len(meta['docs'])}")
        continue
    for j, (doc, expected) in enumerate(zip(docs, meta["docs"])):
        checked += compare_doc(dump_accessors(doc), expected, f"{name}.rust.spacy doc {j}")
def _json_val(v):
    if isinstance(v, tuple):
        return [_json_val(x) for x in v]
    if isinstance(v, list):
        return [_json_val(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return repr(v)

    if name == "userdata":
        for j, (doc, expected_ud) in enumerate(zip(docs, meta["user_data"])):
            got_keys = [[list(k), _json_val(v)] for k, v in doc.user_data.items()]
            if got_keys != expected_ud:
                failures.append(f"userdata doc {j}: user_data differs\n  got:  {got_keys}\n  want: {expected_ud}")
            checked += 1
    checked += 1

# the Rust-built DocBin container (built from from_bytes docs in Rust)
out_path = f"{OUT}/default.rustbuilt.spacy"
if os.path.exists(out_path):
    with open(out_path, "rb") as f:
        rust_bytes = f.read()
    bin = PyDocBin().from_bytes(rust_bytes)
    docs = list(bin.get_docs(vocab))
    with open(f"{FIX}/docbin/default.meta.json", encoding="utf8") as f:
        meta = json.load(f)
    if len(docs) != len(meta["docs"]):
        failures.append(f"default.rustbuilt.spacy: doc count differs")
    else:
        for j, (doc, expected) in enumerate(zip(docs, meta["docs"])):
            checked += compare_doc(dump_accessors(doc), expected, f"default.rustbuilt doc {j}")
    checked += 1
else:
    failures.append("default.rustbuilt.spacy: missing from out/")


# ---------------------------------------------------------------------------

print(f"checked {checked} fields/payloads")
if failures:
    print(f"\n{len(failures)} FAILURES:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ALL RUST-BYTES CHECKS PASSED")
