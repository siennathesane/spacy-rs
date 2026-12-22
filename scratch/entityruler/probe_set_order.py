"""Probe 2: CPython set iteration order for EntityRuler match dedup,
standalone from_bytes quirk, same-length overlap tie, id edge cases.
Run: .venv/bin/python -I scratch/entityruler/probe_set_order.py
"""
import json

import spacy
from spacy.pipeline.entityruler import EntityRuler

nlp = spacy.blank("en")

print("== A. standalone from_bytes: phrase drop quirk ==")
r1 = EntityRuler(nlp)
r1.add_patterns([
    {"label": "ORG", "pattern": "Apple"},
    {"label": "GPE", "pattern": [{"LOWER": "london"}]},
])
b = r1.to_bytes()
r2 = EntityRuler(nlp)
r2.from_bytes(b)
d2 = r2(nlp("Apple and London"))
print("after from_bytes ents:", [(e.text, e.label_) for e in d2.ents])
print("phrase_matcher len:", len(r2.phrase_matcher), "matcher keys:", len(r2.matcher))
print("overwrite:", r2.overwrite, "attr:", r2.phrase_matcher_attr, "sep:", repr(r2.ent_id_sep))

print()
print("== B. set iteration order == matches sorted input list ==")
# Raw mechanics: what order does the set(list of tuples) iterate in?
entries = []
r3 = EntityRuler(nlp)
r3.add_patterns([
    {"label": "AAA", "pattern": [{"ORTH": "Apple"}]},
    {"label": "BBB", "pattern": [{"ORTH": "Apple"}]},
    {"label": "CCC", "pattern": [{"ORTH": "Apple"}]},
    {"label": "DDD", "pattern": [{"ORTH": "Apple"}]},
    {"label": "EEE", "pattern": [{"ORTH": "Apple"}]},
])
d3 = nlp("Apple pie")
matches = list(r3.matcher(d3)) + list(r3.phrase_matcher(d3))
print("matcher emission order:", [(nlp.vocab.strings[m[0]], m[1], m[2]) for m in matches])
filtered = [(m_id, s, e) for m_id, s, e in matches if s != e]
s = set(filtered)
print("set iteration order:", [(nlp.vocab.strings[x[0]], x[1], x[2]) for x in s])
print("hashes:", {nlp.vocab.strings[x[0]]: hex(hash(x)) for x in s})
final = sorted(s, key=lambda m: (m[2] - m[1], -m[1]), reverse=True)
print("sorted final:", [(nlp.vocab.strings[m[0]], m[1], m[2]) for m in final])

print()
print("== C. same-length overlap at different starts ==")
r4 = EntityRuler(nlp)
r4.add_patterns([
    {"label": "AB", "pattern": [{"ORTH": "a"}, {"ORTH": "b"}, {"ORTH": "c"}]},
    {"label": "BC", "pattern": [{"ORTH": "b"}, {"ORTH": "c"}, {"ORTH": "d"}]},
    {"label": "XY", "pattern": "c d e"},
])
d4 = r4(nlp("a b c d e"))
print("ents:", [(e.start, e.end, e.text, e.label_) for e in d4.ents])

print()
print("== D. id=None and id='' edge cases ==")
r5 = EntityRuler(nlp)
try:
    r5.add_patterns([{"label": "X1", "pattern": "Berlin", "id": None}])
    d5 = r5(nlp("Berlin now"))
    print("id=None ok, ents:", [(e.text, e.label_, e.id_) for e in d5.ents], "ent_ids:", r5.ent_ids)
except Exception as ex:
    print("id=None raised:", type(ex).__name__, ex)

r6 = EntityRuler(nlp)
try:
    r6.add_patterns([{"label": "X2", "pattern": "Berlin", "id": ""}])
    d6 = r6(nlp("Berlin now"))
    print("id='' ok, ents:", [(e.text, e.label_, e.id_) for e in d6.ents], "ent_ids:", r6.ent_ids)
except Exception as ex:
    print("id='' raised:", type(ex).__name__, ex)

print()
print("== E. label with sep in it directly (no id key) ==")
r7 = EntityRuler(nlp)
r7.add_patterns([{"label": "GPE||manual", "pattern": "Berlin"}])
d7 = r7(nlp("Berlin now"))
print("ents:", [(e.text, e.label_, e.id_) for e in d7.ents], "labels:", r7.labels, "ent_ids:", r7.ent_ids)

print()
print("== F. extra keys in pattern entries ignored ==")
r8 = EntityRuler(nlp)
r8.add_patterns([{"label": "EX", "pattern": "Berlin", "attrs": {"POS": "NOUN"}, "pattern_id": 5, "extra": 1}])
d8 = r8(nlp("Berlin now"))
print("ents:", [(e.text, e.label_) for e in d8.ents], "patterns:", r8.patterns)

print()
print("== G. numeric label (int), token pattern ==")
from spacy.matcher import Matcher
r9 = EntityRuler(nlp)
r9.add_patterns([{"label": 42, "pattern": [{"ORTH": "Berlin"}]}])
d9 = r9(nlp("Berlin now"))
print("int label ents:", [(e.text, repr(e.label_)) for e in d9.ents])
r9b = EntityRuler(nlp)
r9b.add_patterns([{"label": 42, "pattern": [{"ORTH": "Berlin"}], "id": "x"}])
d9b = r9b(nlp("Berlin now"))
print("int label + id ents:", [(e.text, repr(e.label_), repr(e.id_)) for e in d9b.ents])

print()
print("== G2. id='' on a TOKEN pattern (asymmetric vs string) ==")
r9c = EntityRuler(nlp)
r9c.add_patterns([{"label": "X3", "pattern": [{"ORTH": "Berlin"}], "id": ""}])
d9c = r9c(nlp("Berlin now"))
print("token id='' ents:", [(e.text, e.label_, repr(e.id_)) for e in d9c.ents], "ent_ids:", r9c.ent_ids)
r9d = EntityRuler(nlp)
r9d.add_patterns([{"label": "X4", "pattern": [{"ORTH": "Berlin"}], "id": None}])
d9d = r9d(nlp("Berlin now"))
print("token id=None ents:", [(e.text, e.label_, repr(e.id_)) for e in d9d.ents], "ent_ids:", r9d.ent_ids)

print()
print("== H. token ent_type check uses pre-existing only; multiple same ruler runs ==")
from spacy.tokens import Doc, Span
rA = EntityRuler(nlp, overwrite_ents=True)
rA.add_patterns([
    {"label": "L1", "pattern": [{"ORTH": "w0"}]},
    {"label": "L2", "pattern": [{"ORTH": "w0"}, {"ORTH": "w1"}]},
])
words = ["w0", "w1", "w2"]
doc0 = Doc(nlp.vocab, words=words, spaces=[True, True, False])
doc0.ents = [Span(doc0, 0, 2, label="OLD")]
out = rA(doc0)
print("overwrite:", [(e.text, e.label_) for e in out.ents])

print()
print("== I. phrase + token same span different labels (set order across matchers) ==")
rB = EntityRuler(nlp)
rB.add_patterns([
    {"label": "PHR", "pattern": "Apple"},
    {"label": "TOK", "pattern": [{"ORTH": "Apple"}]},
])
dB = rB(nlp("Apple pie"))
ms = list(rB.matcher(dB)) + list(rB.phrase_matcher(dB))
print("emission:", [(nlp.vocab.strings[m[0]], m[1], m[2]) for m in ms])
print("ents:", [(e.text, e.label_) for e in dB.ents])

print()
print("== J. zero-length matches excluded? ==")
from spacy.matcher import Matcher
rC = EntityRuler(nlp)
rC.add_patterns([{"label": "OPT", "pattern": [{"ORTH": "q"}, {"OP": "?"}]}])
dC = rC(nlp("q x"))
print("ents:", [(e.start, e.end, e.label_) for e in dC.ents])
