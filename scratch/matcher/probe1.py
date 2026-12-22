import spacy
from spacy.matcher import Matcher, PhraseMatcher

nlp = spacy.blank("en")
V = nlp.vocab

# --- PhraseMatcher int keys
pm = PhraseMatcher(V)
try:
    pm.add(777, [nlp("hello world")])
    d = nlp("say hello world now")
    print("PM int key:", pm(d))
except Exception as e:
    print("PM int key error:", type(e).__name__, e)

# --- PhraseMatcher label iteration order at one terminal node (preshed order)
pm2 = PhraseMatcher(V)
pm2.add("alpha", [nlp("new york")])
pm2.add("zeta", [nlp("new york")])
pm2.add("mid", [nlp("new york")])
d = nlp("in new york city")
print("PM multi-label order:", [(V.strings[m[0]], m[1], m[2]) for m in pm2(d)])

# order dependence: reverse insertion
pm3 = PhraseMatcher(V)
pm3.add("zeta", [nlp("new york")])
pm3.add("alpha", [nlp("new york")])
print("PM multi-label order rev:", [(V.strings[m[0]], m[1], m[2]) for m in pm3(d)])

# --- Matcher edge OP {0}
m = Matcher(V)
m.add("Z", [[{"ORTH": "a", "OP": "{0}"}]])
d2 = nlp("a b a")
print("OP {0} only-token:", m(d2))
m.add("Z2", [[{"ORTH": "a", "OP": "{0}"}, {"ORTH": "b"}]])
print("OP {0} prefix:", m(d2))

# --- Span matching
m4 = Matcher(V)
m4.add("S", [[{"LOWER": "b"}]])
sp = d2[1:3]
print("Span match:", m4(sp))

# --- greedy FIRST/LONGEST
d3 = nlp("one two three four")
m5 = Matcher(V)
m5.add("G", [[{"LOWER": {"IN": ["one", "two", "three"]}}, {"LOWER": "two", "OP": "*"}]], greedy="FIRST")
print("greedy FIRST:", m5(d3))
m6 = Matcher(V, validate=True)
m6.add("G", [[{"LOWER": {"IN": ["one", "two", "three"]}}, {"LOWER": "two", "OP": "*"}]], greedy="LONGEST")
print("greedy LONGEST:", m6(d3))

# --- match ordering: multiple keys, overlapping
d4 = nlp("a b c")
m7 = Matcher(V)
m7.add("K2", [[{"ORTH": "a"}], [{"ORTH": "a"}, {"ORTH": "b"}]])
m7.add("K1", [[{"ORTH": "b"}]])
print("order:", m7(d4))
