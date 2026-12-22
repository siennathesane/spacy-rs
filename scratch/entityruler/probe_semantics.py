"""Probe EntityRuler exact semantics: from_bytes phrase quirk, tie order,
id flow, disk format. Run: .venv/bin/python -I scratch/entityruler/probe_semantics.py
"""
import inspect
import json

import spacy
from spacy.pipeline.entityruler import EntityRuler

nlp = spacy.blank("en")

print("== 1. from_bytes round trip: does the phrase pattern survive? ==")
ruler = nlp.add_pipe("entity_ruler")
ruler.add_patterns([
    {"label": "ORG", "pattern": "Apple"},
    {"label": "GPE", "pattern": [{"LOWER": "london"}]},
])
doc = nlp("Apple and London")
print("before bytes:", [(e.text, e.label_, e.kb_id_, e.id_) for e in doc.ents])
b = ruler.to_bytes()
print("bytes head:", b[:24])
ruler2 = nlp.add_pipe("entity_ruler", name="er2")
ruler2.from_bytes(b)
doc2 = nlp("Apple and London")
print("after bytes:", [(e.text, e.label_, e.kb_id_, e.id_) for e in doc2.ents])
print("phrase_matcher len:", len(ruler2.phrase_matcher), "token_patterns:", dict(ruler2.token_patterns))

print()
print("== 2. same-span different-label tie resolution (5 runs, new ruler each) ==")
patterns = [
    {"label": "AAA", "pattern": [{"ORTH": "Apple"}]},
    {"label": "BBB", "pattern": [{"ORTH": "Apple"}]},
    {"label": "CCC", "pattern": [{"ORTH": "Apple"}]},
    {"label": "DDD", "pattern": [{"ORTH": "Apple"}]},
    {"label": "EEE", "pattern": [{"ORTH": "Apple"}]},
]
for run in range(3):
    nlp2 = spacy.blank("en")
    r = nlp2.add_pipe("entity_ruler")
    # vary insertion order per run
    r.add_patterns(patterns[run:] + patterns[:run])
    d = nlp2("Apple pie")
    print(f"run {run}: labels={[(e.text, e.label_) for e in d.ents]}")

print()
print("== 3. overlap resolution: longest wins, earliest start on tie ==")
nlp3 = spacy.blank("en")
r3 = nlp3.add_pipe("entity_ruler")
r3.add_patterns([
    {"label": "SHORT", "pattern": "Francisco"},
    {"label": "LONG", "pattern": "San Francisco"},
    {"label": "LEFT", "pattern": "new"},
    {"label": "RIGHT", "pattern": [{"ORTH": "york"}, {"ORTH": "city"}]},
    {"label": "MID", "pattern": "York City"},
])
d3 = nlp3("San Francisco is nice. new york city is nice")
print([(e.start, e.end, e.text, e.label_) for e in d3.ents])

print()
print("== 4. id flow: label stripped, ent id via span.id / kb_id ==")
nlp4 = spacy.blank("en")
r4 = nlp4.add_pipe("entity_ruler")
r4.add_patterns([
    {"label": "GPE", "pattern": "Berlin", "id": "berlin-1"},
    {"label": "GPE", "pattern": "Paris", "id": "paris-2"},
    {"label": "PLAIN", "pattern": "Rome"},
])
d4 = nlp4("Berlin Paris Rome")
for e in d4.ents:
    print("ent:", e.text, "label:", e.label_, "id:", e.id_, "kb_id:", repr(e.kb_id_), "ent_id_", repr(e.start))
print("token ent_id_:", [t.ent_id_ for t in d4], "ent_kb_id_:", [t.ent_kb_id_ for t in d4])
print("matcher keys:", [nlp4.vocab.strings[k] for k in r4.matcher.keys()])

print()
print("== 5. to_disk file names + cfg content ==")
import tempfile, os, srsly
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "er")
    r4.to_disk(path)
    for root, dirs, files in os.walk(td):
        for f in files:
            fp = os.path.join(root, f)
            print("file:", os.path.relpath(fp, td), os.path.getsize(fp), "bytes")
    cfg = srsly.read_json(os.path.join(path, "cfg"))
    print("cfg:", cfg)
    lines = list(srsly.read_jsonl(os.path.join(path, "patterns.jsonl")))
    print("patterns.jsonl:", lines)

print()
print("== 6. overwrite_ents semantics with pre-existing ents ==")
from spacy.tokens import Doc, Span
nlp5 = spacy.blank("en")
r5 = nlp5.add_pipe("entity_ruler", config={"overwrite_ents": False})
r5.add_patterns([{"label": "RULE", "pattern": "hello"}])
r5o = nlp5.add_pipe("entity_ruler", name="er_over", config={"overwrite_ents": True})
r5o.add_patterns([{"label": "OVER", "pattern": [{"ORTH": "hello"}, {"ORTH": "world"}]}])

def make_doc(text, pre_ents):
    words = text.split()
    doc = Doc(nlp5.vocab, words=words, spaces=[True] * (len(words) - 1) + [False])
    for (s, e, lbl) in pre_ents:
        doc.ents = [Span(doc, s, e, label=lbl)]
    return doc

d5 = make_doc("hello world now", [(0, 2, "NER")])
d5 = r5o(d5)
print("overwrite=True, NER(0,2) vs OVER(0,2):", [(e.text, e.label_) for e in d5.ents])
d5b = make_doc("hello world now", [(1, 3, "NER")])
d5b = r5o(d5b)
print("overwrite=True, NER(1,3) vs OVER(0,2):", [(e.text, e.label_) for e in d5b.ents])
r5f = nlp5.add_pipe("entity_ruler", name="er_false")
r5f.add_patterns([{"label": "KEEP", "pattern": [{"ORTH": "hello"}]}])
d5c = make_doc("hello world now", [(0, 2, "NER")])
d5c = r5f(d5c)
print("overwrite=False, NER(0,2) vs KEEP(0,1):", [(e.text, e.label_) for e in d5c.ents])

print()
print("== 7. W036 empty ruler: ents on empty doc path / no patterns ==")
import warnings
nlp6 = spacy.blank("en")
r6 = nlp6.add_pipe("entity_ruler")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    d6 = r6(nlp6("some text"))
    print("warnings:", [str(x.message) for x in w])
    print("ents:", d6.ents)

print()
print("== 8. patterns property round trip ordering ==")
r8 = EntityRuler(nlp6)
r8.add_patterns([
    {"label": "T1", "pattern": [{"LOWER": "a"}]},
    {"label": "P1", "pattern": "phrase b"},
    {"label": "T2", "pattern": [{"LOWER": "c"}], "id": "x"},
])
print("patterns:", json.dumps(r8.patterns))
print("labels:", r8.labels, "ent_ids:", r8.ent_ids)
