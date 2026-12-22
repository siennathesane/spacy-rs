"""Dumps SpanGroup semantics + wire-format fixtures for the Rust differential
tests: to_bytes hex for exact byte parity, decoded from_bytes content,
mutation traces (setitem / delitem / append / extend / concat), and
spacy.util.filter_spans cases.

  .venv/bin/python -I scratch/spans/dump_span_group_fixture.py <out-json>
"""
import json
import struct
import sys

import numpy as np
import srsly
import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.tokens import SpanGroup  # noqa: E402
from spacy.util import filter_spans  # noqa: E402

OUT = sys.argv[1]

nlp = spacy.blank("en")
doc = nlp("the quick brown fox jumps over the lazy dog .")

cases = []

# --- case 1: plain group (name, spans, scalar attrs) -------------------------
g = SpanGroup(
    doc,
    name="errors",
    spans=[doc[0:2], doc[2:4], doc[4:6]],
    attrs={"annotator": "matt", "version": 2, "weight": 1.5, "ok": True, "note": None},
)
cases.append(
    {
        "kind": "group",
        "label": "plain",
        "name": g.name,
        "attrs": dict(g.attrs),
        "attrs_list": [[k, v] for k, v in g.attrs.items()],
        "spans": [[s.start, s.end, s.label_, s.kb_id_, s.id_] for s in g],
        "chars": [[s.start_char, s.end_char] for s in g],
        "bytes_hex": g.to_bytes().hex(),
    }
)

# --- case 2: empty group -----------------------------------------------------
g = SpanGroup(doc)
cases.append(
    {
        "kind": "group",
        "label": "empty",
        "name": g.name,
        "attrs": dict(g.attrs),
        "attrs_list": [],
        "spans": [],
        "chars": [],
        "bytes_hex": g.to_bytes().hex(),
    }
)

# --- case 3: attrs with a float32 numpy array (spancat scores) ---------------
g = SpanGroup(doc, name="sc", spans=[doc[0:3], doc[3:6]], attrs={})
g.attrs["scores"] = np.array([np.float32(0.9), np.float32(0.25)], dtype=np.float32)
cases.append(
    {
        "kind": "group",
        "label": "numpy_scores",
        "name": g.name,
        "attrs": {"annotator": "x"},
        "attrs_list": [[k, v] for k, v in g.attrs.items() if k != "scores"],
        "scores_shape": list(g.attrs["scores"].shape),
        "scores": [float(x) for x in g.attrs["scores"]],
        "spans": [[s.start, s.end, s.label_, s.kb_id_, s.id_] for s in g],
        "chars": [[s.start_char, s.end_char] for s in g],
        "bytes_hex": g.to_bytes().hex(),
    }
)

# --- case 4: labeled spans (label/kb_id/id hashes) ---------------------------
lab = doc.vocab.strings.add("DISEASE")
kb = doc.vocab.strings.add("UMLS:C0011849")
sid = doc.vocab.strings.add("ent_1")
g = SpanGroup(doc, name="labeled")
g.append(doc[0:3])
g[0] = spacy.tokens.Span(doc, 0, 3, label=lab, kb_id=kb, span_id=sid)
cases.append(
    {
        "kind": "group",
        "label": "labeled",
        "name": g.name,
        "attrs": {},
        "attrs_list": [],
        "hashes": {"DISEASE": lab, "UMLS:C0011849": kb, "ent_1": sid},
        "spans": [[s.start, s.end, s.label_, s.kb_id_, s.id_] for s in g],
        "chars": [[s.start_char, s.end_char] for s in g],
        "bytes_hex": g.to_bytes().hex(),
    }
)

# --- mutation traces ---------------------------------------------------------
def trace():
    events = []
    doc2 = nlp("the quick brown fox jumps over the lazy dog .")
    g = SpanGroup(doc2, name="t", spans=[doc2[0:2], doc2[2:4], doc2[4:6], doc2[6:8]],
                  attrs={"a": 1})
    events.append(("init", [[s.start, s.end] for s in g]))
    del g[1]
    events.append(("del_1", [[s.start, s.end] for s in g]))
    del g[0]
    events.append(("del_0", [[s.start, s.end] for s in g]))
    g.extend([doc2[0:1], doc2[8:10]])
    events.append(("extend", [[s.start, s.end] for s in g]))
    g[0] = doc2[1:3]
    events.append(("set_0", [[s.start, s.end] for s in g]))
    g.append(doc2[9:10])
    events.append(("append", [[s.start, s.end] for s in g]))
    events.append(("neg_getitem", [g[-1].start, g[-1].end]))
    try:
        g[9]
    except IndexError as e:
        events.append(("E856_get", str(e)))
    try:
        g[-9]
    except IndexError as e:
        events.append(("E856_get_neg", str(e)))
    # concat attrs merge: self wins
    other = SpanGroup(doc2, name="t2", spans=[doc2[5:6]], attrs={"a": 99, "b": 2})
    g += other
    events.append(("iadd_attrs", [[k, v] for k, v in g.attrs.items()]))
    events.append(("iadd_spans", [[s.start, s.end] for s in g]))
    events.append(("iadd_name", g.name))
    # has_overlap
    ov = SpanGroup(doc2, spans=[doc2[0:3], doc2[2:5]])
    nov = SpanGroup(doc2, spans=[doc2[0:3], doc2[3:5]])
    events.append(("has_overlap", [ov.has_overlap, nov.has_overlap]))
    return events


cases.append({"kind": "trace", "label": "mutations", "events": trace()})

# --- SpanGroups-level bytes --------------------------------------------------
doc.spans.clear()
doc.spans["k1"] = [doc[0:1]]
doc.spans["k2"] = [doc[1:2], doc[2:3]]
same = doc.spans["k1"].to_bytes()
doc.spans["k3"] = doc.spans["k1"].copy()  # distinct group, same bytes
cases.append(
    {
        "kind": "spangroups",
        "label": "multi",
        "bytes_hex": doc.spans.to_bytes().hex(),
        "keys": list(doc.spans.keys()),
        "empty_hex": spacy.tokens._dict_proxies.SpanGroups(doc).to_bytes().hex(),
    }
)

# --- filter_spans cases ------------------------------------------------------
fs_cases = []
spans_lists = [
    [(0, 2), (1, 3), (2, 5), (4, 6)],
    [(0, 5), (1, 2), (3, 4)],
    [(0, 2), (0, 2)],  # exact duplicate
    [(3, 5), (0, 2), (1, 6)],
    [(0, 1)],
    [],
]
for spans_list in spans_lists:
    spans = [spacy.tokens.Span(doc, s, e) for (s, e) in spans_list]
    kept = filter_spans(spans)
    fs_cases.append(
        {
            "input": spans_list,
            "kept": [[s.start, s.end] for s in kept],
        }
    )
cases.append({"kind": "filter_spans", "label": "cases", "cases": fs_cases})

with open(OUT, "w") as f:
    json.dump({"spacy_version": spacy.__version__, "cases": cases}, f, indent=1)
print("cases:", [c["label"] for c in cases])
