import spacy
from spacy.matcher import Matcher
nlp = spacy.blank("en")
V = nlp.vocab
d3 = nlp("one two three four")

m5 = Matcher(V)
m5.add("G", [[{"LOWER": {"IN": ["one", "two", "three"]}}, {"LOWER": "two", "OP": "*"}]])
print("no filter:", m5(d3))

m5f = Matcher(V)
m5f.add("G", [[{"LOWER": {"IN": ["one", "two", "three"]}}, {"LOWER": "two", "OP": "*"}]], greedy="FIRST")
print("FIRST:", m5f(d3))
m5l = Matcher(V)
m5l.add("G", [[{"LOWER": {"IN": ["one", "two", "three"]}}, {"LOWER": "two", "OP": "*"}]], greedy="LONGEST")
print("LONGEST:", m5l(d3))

# quantifier variety on a longer doc
d5 = nlp("a b b b c")
cases = {
    "star": [[{"ORTH": "b", "OP": "*"}]],
    "plus": [[{"ORTH": "b", "OP": "+"}]],
    "opt": [[{"ORTH": "b", "OP": "?"}]],
    "neg": [[{"ORTH": "b", "OP": "!"}]],
    "n2": [[{"ORTH": "b", "OP": "{2}"}]],
    "n2m3": [[{"ORTH": "b", "OP": "{2,3}"}]],
    "nm_open": [[{"ORTH": "b", "OP": "{1,}"}]],
    "n0m2": [[{"ORTH": "b", "OP": "{,2}"}]],
    "plus_2tok": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "+"}]],
    "opt_mid": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "?"}, {"ORTH": "b"}]],
    "opt_end2": [[{"ORTH": "b"}, {"ORTH": "b", "OP": "?"}]],
    "star_end": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "*"}]],
    "neg_seq": [[{"ORTH": {"NOT_IN": ["b", "c"]}}, {"ORTH": "b"}]],
    "any": [[{}]],
}
for name, pats in cases.items():
    mm = Matcher(V)
    mm.add("X", pats)
    print(name, mm(d5))
# bad ops: same inputs rejected?
for op in ["{5,3}", "{x}", "{3,x}", "1", "**", "{3"]:
    mm = Matcher(V)
    try:
        mm.add("X", [[{"ORTH": "a", "OP": op}]])
        print("op", op, "accepted", mm(d5))
    except Exception as e:
        print("op", op, "rejected:", type(e).__name__)
