"""Dump Python ground-truth fixtures for the spacy-matcher crate.

Run with the venv python: .venv/bin/python -I scratch/matcher/dump_matcher_fixtures.py
Writes:
  crates/spacy-matcher/tests/fixtures/matcher_docs.json     (doc corpus)
  crates/spacy-matcher/tests/fixtures/matcher_cases.json    (pattern cases + matches)
  crates/spacy-matcher/tests/fixtures/entityruler_patterns.msgpack (byte round-trip)
"""
import json
import sys
from pathlib import Path

import srsly
import spacy

assert spacy.__version__ == "3.8.21", f"version pin: {spacy.__version__}"

VENV = Path("/Users/sienna/Development/spacy-rs/.venv")
MODEL = VENV / "lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-matcher/tests/fixtures")
FIXTURES.mkdir(parents=True, exist_ok=True)

from spacy.matcher import Matcher, PhraseMatcher  # noqa: E402
from spacy.errors import MatchPatternError  # noqa: E402

nlp = spacy.blank("en")
V = nlp.vocab
sm = spacy.load(MODEL)

# ---------------------------------------------------------------- docs
BLANK_TEXTS = [
    "Hello world, hello WORLD!",
    "one two three four five",
    "a b b b c",
    "Apple is hiring in London. Tim Cook is the CEO.",
    "hop hope hoped hopping hop",
    "The quick brown fox jumps over the lazy dog",
    "Email me at foo.bar@example.com or visit https://example.com/x",
    "1,234.56 and 3/4 and 45%",
    "Dr. Smith went to Washington D.C. on Jan. 5th",
    "NEW YORK and New York and new york",
    "   spaces   everywhere   ",
    "Punct!!! Everywhere??? --dash-- (parens) [brackets]",
    "Uppercase LOWERCASE TitleCase miXeD",
    "10 little pigs, 20 cows",
    "delete the the the duplicated words",
    "CamelCaseWord and snake_case_word",
    "pi is pi; naive cafe",
    "Run ran RUN Running runs",
    "x",
    "",
    "In 2024 Apple announced Vision Pro 2 at WWDC.",
    "The cat sat. The dog barked! A bird flew?",
    "World Wide Web sites: web.com, WWW.ORG",
    "Meet me @ 5pm, ok? ok.",
]

ANNOTATED_TEXTS = [
    "Apple is looking at buying U.K. startup for $1 billion.",
    "Tim Cook visited New York City on Tuesday morning.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "She ran quickly to the store and bought five apples.",
    "Google was founded by Larry Page and Sergey Brin in 1998.",
    "Amazon announced a new service in London last week.",
    "I have three cats; they were running around happily yesterday.",
    "Microsoft acquired GitHub for $7.5 billion in stock shares.",
]


def dump_doc(doc, name, stop_lowers):
    out = {
        "name": name,
        "text": doc.text,
        "words": [t.text for t in doc],
        "spaces": [bool(t.whitespace_) for t in doc],
        "norms": [t.norm_ for t in doc],
        "tags": None,
        "pos": None,
        "lemmas": None,
        "morphs": None,
        "deps": None,
        "ents": [[e.start, e.end, e.label_] for e in doc.ents],
        "stop_lowers": stop_lowers,
    }
    if doc.has_annotation("TAG"):
        out["tags"] = [t.tag_ for t in doc]
    if doc.has_annotation("POS"):
        out["pos"] = [t.pos_ for t in doc]
    if doc.has_annotation("LEMMA"):
        out["lemmas"] = [t.lemma_ for t in doc]
    if doc.has_annotation("MORPH"):
        out["morphs"] = [((str(t.morph) if t.morph else "_")) if t.has_morph() else None for t in doc]
    if doc.has_annotation("DEP"):
        out["deps"] = [t.dep_ for t in doc]
    return out


docs = []
for i, text in enumerate(BLANK_TEXTS):
    doc = nlp(text)
    stop_lowers = sorted({t.lower_ for t in doc if t.is_stop})
    docs.append(dump_doc(doc, f"b{i:02d}", stop_lowers))
for i, text in enumerate(ANNOTATED_TEXTS):
    doc = sm(text)
    stop_lowers = sorted({t.lower_ for t in doc if t.is_stop})
    docs.append(dump_doc(doc, f"a{i:02d}", stop_lowers))

blank_names = [d["name"] for d in docs[: len(BLANK_TEXTS)]]
annotated_names = [d["name"] for d in docs[len(BLANK_TEXTS) :]]

(FIXTURES / "matcher_docs.json").write_text(json.dumps(docs, ensure_ascii=False))
print(f"docs: {len(docs)} ({len(blank_names)} blank, {len(annotated_names)} annotated)")

# ---------------------------------------------------------------- cases
# each case: id, docs (blank|annotated|all), rules [{key, patterns, greedy,
# on_match}], validate, allow_missing; matches dumped per doc
cases = []


def add_case(cid, rule_specs, docs_group="blank", validate=True, allow_missing=False, on_match_probe=False):
    case = {
        "id": cid,
        "docs": docs_group,
        "validate": validate,
        "allow_missing": allow_missing,
        "rules": [],
        "matches": {},
        "expect_error": None,
    }
    m = Matcher(V, validate=validate)
    err = None
    for spec in rule_specs:
        case["rules"].append(spec)  # record even when it fails, for replay
        kwargs = {}
        if spec.get("greedy"):
            kwargs["greedy"] = spec["greedy"]
        if spec.get("on_match"):
            kwargs["on_match"] = lambda matcher, doc, i, matches: None
        try:
            m.add(spec["key"], spec["patterns"], **kwargs)
        except Exception as e:
            err = error_code(e)
            break
    if err is not None:
        case["expect_error"] = {"scope": "add", "code": err}
        cases.append(case)
        return
    doc_names = {
        "blank": blank_names,
        "annotated": annotated_names,
        "all": blank_names + annotated_names,
    }[docs_group]
    call_err = None
    for name in doc_names:
        # rebuild the same doc object from the corpus texts
        text = next(d["text"] for d in docs if d["name"] == name)
        doc = sm(text) if name.startswith("a") else nlp(text)
        try:
            matches = m(doc, allow_missing=allow_missing)
        except Exception as e:
            call_err = {"scope": "call", "code": error_code(e), "doc": name}
            break
        case["matches"][name] = [[int(mid), int(s), int(e)] for (mid, s, e) in matches]
    if call_err is not None:
        case["expect_error"] = call_err
        case["matches"] = {}
    cases.append(case)


def error_code(e):
    """Classify a Python error into the code the Rust port asserts on."""
    if isinstance(e, MatchPatternError):
        return "schema"
    msg = str(e)
    for code in ["E012", "E011", "E152", "E153", "E154", "E155", "E175", "E947", "E948", "E171", "E178", "E179"]:
        if code in msg:
            return code
    return type(e).__name__


# --- exact-text attrs -------------------------------------------------------
add_case("T01", [{"key": "HELLO", "patterns": [[{"ORTH": "Hello"}]]}])
add_case("T02", [{"key": "HELLO", "patterns": [[{"TEXT": "Hello"}]]}])
add_case("T03", [{"key": "LOW", "patterns": [[{"LOWER": "hello"}]]}])
add_case("T04", [{"key": "THE_DOG", "patterns": [[{"LOWER": "the"}, {"LOWER": "lazy"}, {"LOWER": "dog"}]]}])
add_case("T05", [{"key": "MULTI", "patterns": [[{"LOWER": "hello"}, {"ORTH": "world"}], [{"ORTH": "world"}, {"ORTH": ","}]]}], "all")
add_case("T06", [{"key": "CASES", "patterns": [[{"ORTH": "New"}, {"ORTH": "York"}], [{"ORTH": "new"}, {"ORTH": "york"}], [{"ORTH": "NEW"}, {"ORTH": "YORK"}]]}])
add_case("T07", [{"key": "STRKEY", "patterns": [[{"ORTH": "Apple"}]]}, {"key": 42, "patterns": [[{"ORTH": "world"}]]}], "all")
# reserved-symbol key: "NOUN" normalizes to the symbol id 92, so key 92 collides
add_case("T08", [{"key": "NOUN", "patterns": [[{"ORTH": "world"}]]}, {"key": 92, "patterns": [[{"ORTH": "Apple"}]]}], "all")

# --- quantifiers ------------------------------------------------------------
add_case("Q01", [{"key": "STAR", "patterns": [[{"ORTH": "b", "OP": "*"}]]}])
add_case("Q02", [{"key": "PLUS", "patterns": [[{"ORTH": "b", "OP": "+"}]]}])
add_case("Q03", [{"key": "OPT", "patterns": [[{"ORTH": "b", "OP": "?"}]]}])
add_case("Q04", [{"key": "NEG", "patterns": [[{"ORTH": "b", "OP": "!"}]]}])
add_case("Q05", [{"key": "N2", "patterns": [[{"ORTH": "b", "OP": "{2}"}]]}])
add_case("Q06", [{"key": "N2M3", "patterns": [[{"ORTH": "b", "OP": "{2,3}"}]]}])
add_case("Q07", [{"key": "NOPEN", "patterns": [[{"ORTH": "b", "OP": "{1,}"}]]}])
add_case("Q08", [{"key": "N0M2", "patterns": [[{"ORTH": "b", "OP": "{,2}"}]]}])
add_case("Q09", [{"key": "Z0", "patterns": [[{"ORTH": "a", "OP": "{0}"}, {"ORTH": "b"}]]}])
add_case("Q10", [{"key": "ANY", "patterns": [[{}]]}], "all")
add_case("Q11", [{"key": "ANYSTAR", "patterns": [[{"OP": "*"}]]}])
add_case("Q12", [{"key": "OPTMID", "patterns": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "?"}, {"ORTH": "b"}]]}])
add_case("Q13", [{"key": "OPTEND", "patterns": [[{"ORTH": "b"}, {"ORTH": "b", "OP": "?"}]]}])
add_case("Q14", [{"key": "STAREND", "patterns": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "*"}]]}])
add_case("Q15", [{"key": "PLUS2", "patterns": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "+"}]]}])
add_case("Q16", [{"key": "NESTED", "patterns": [[{"ORTH": "b", "OP": "+"}, {"ORTH": "c", "OP": "?"}]]}])
add_case("Q17", [{"key": "RUNS", "patterns": [[{"ORTH": {"REGEX": "(?i)run"}}, {"ORTH": {"REGEX": "(?i)run"}, "OP": "*"}]]}], "all")
add_case("Q18", [{"key": "NEGSEQ", "patterns": [[{"ORTH": {"NOT_IN": ["b", "c"]}}, {"ORTH": "b"}]]}])
add_case("Q19", [{"key": "WORDS", "patterns": [[{"ORTH": "the", "OP": "{1,2}"}, {"ORTH": {"IN": ["lazy", "dog", "quick"]}}]]}])
add_case("Q20", [{"key": "Q", "patterns": [[{"LOWER": "hello", "OP": "?"}], [{"LOWER": "hello"}]], "greedy": "FIRST"}], "all")

# --- value operators --------------------------------------------------------
add_case("V01", [{"key": "IN", "patterns": [[{"ORTH": {"IN": ["NEW", "York", "world"]}}]]}])
add_case("V02", [{"key": "NOTIN", "patterns": [[{"ORTH": {"NOT_IN": ["the", ",", "."]}}]]}])
add_case("V03", [{"key": "INW", "patterns": [[{"LOWER": {"IN": ["new", "york"]}}]]}], "all")
add_case("V04", [{"key": "RE1", "patterns": [[{"ORTH": {"REGEX": "[Aa]pple"}}]]}], "all")
add_case("V05", [{"key": "RE2", "patterns": [[{"LOWER": {"REGEX": "^h(o|a)p"}}]]}])
add_case("V06", [{"key": "RE3", "patterns": [[{"ORTH": {"REGEX": {"IN": ["^New", "York$"]}}}]]}])
add_case("V07", [{"key": "RE4", "patterns": [[{"ORTH": {"REGEX": "\\d"}}]]}, {"key": "RE5", "patterns": [[{"ORTH": {"REGEX": "^[A-Z]{2,}$"}}]]}], "all")
add_case("V08", [{"key": "LEN_EQ", "patterns": [[{"LENGTH": {"==": 3}}]]}], "all")
add_case("V09", [{"key": "LEN_GT", "patterns": [[{"LENGTH": {">": 4}}]]}], "all")
add_case("V10", [{"key": "LEN_IN", "patterns": [[{"LENGTH": {"IN": [1, 2]}}]]}], "all")
add_case("V11", [{"key": "LEN_LE", "patterns": [[{"LENGTH": {"<=": 5}}]]}], "all")
add_case("V12", [{"key": "LEN_NEQ", "patterns": [[{"LENGTH": {"!=": 1}}]]}], "all")
add_case("V13", [{"key": "LEN_NOTIN", "patterns": [[{"LENGTH": {"NOT_IN": [2, 3, 4]}}]]}], "all")

# --- flags ------------------------------------------------------------------
add_case("F01", [{"key": "TITLE", "patterns": [[{"IS_TITLE": True}]]}], "all")
add_case("F02", [{"key": "UPPER", "patterns": [[{"IS_UPPER": True}]]}], "all")
add_case("F03", [{"key": "LOWERF", "patterns": [[{"IS_LOWER": True}]]}], "all")
add_case("F04", [{"key": "ALPHA", "patterns": [[{"IS_ALPHA": True}]]}], "all")
add_case("F05", [{"key": "DIGIT", "patterns": [[{"IS_DIGIT": True}]]}], "all")
add_case("F06", [{"key": "PUNCT", "patterns": [[{"IS_PUNCT": True}]]}], "all")
add_case("F07", [{"key": "SPACEF", "patterns": [[{"IS_SPACE": True}]]}], "all")
add_case("F08", [{"key": "STOP", "patterns": [[{"IS_STOP": True}]]}], "all")
add_case("F09", [{"key": "NUM", "patterns": [[{"LIKE_NUM": True}]]}], "all")
add_case("F10", [{"key": "EMAIL", "patterns": [[{"LIKE_EMAIL": True}]]}], "all")
add_case("F11", [{"key": "URL", "patterns": [[{"LIKE_URL": True}]]}], "all")
add_case("F12", [{"key": "SENT", "patterns": [[{"IS_SENT_START": True}]]}, {"key": "NOTSENT", "patterns": [[{"SENT_START": False}]]}], "all")
add_case("F13", [{"key": "ASCII", "patterns": [[{"IS_ASCII": False}]]}], "all")
add_case("F14", [{"key": "SPACY", "patterns": [[{"SPACY": True}]]}], "all")
add_case("F15", [{"key": "SENT_NEG", "patterns": [[{"IS_SENT_START": False}, {"IS_TITLE": True}]]}], "all")

# --- annotated-only attrs (also E155 on blank docs) -------------------------
add_case("A01", [{"key": "POSR", "patterns": [[{"POS": "NOUN"}]]}], "annotated")
add_case("A02", [{"key": "POSR", "patterns": [[{"POS": "NOUN"}]]}], "blank", allow_missing=False)
add_case("A03", [{"key": "TAGR", "patterns": [[{"TAG": "NNP"}]]}], "annotated")
add_case("A04", [{"key": "LEMR", "patterns": [[{"LEMMA": "run"}]]}], "annotated")
add_case("A05", [{"key": "DEPR", "patterns": [[{"DEP": "nsubj"}]]}], "annotated")
add_case("A06", [{"key": "MORPHEX", "patterns": [[{"MORPH": "Number=Sing"}]]}], "annotated")
add_case("A07", [{"key": "MORPHIN", "patterns": [[{"MORPH": {"IN": ["Number=Sing", "Number=Plur"]}}]]}], "annotated")
add_case("A08", [{"key": "MORPHSUB", "patterns": [[{"MORPH": {"IS_SUBSET": ["Number=Sing", "Person=3"]}}]]}], "annotated")
add_case("A09", [{"key": "MORPHSUP", "patterns": [[{"MORPH": {"IS_SUPERSET": ["Number=Plur"]}}]]}], "annotated")
add_case("A10", [{"key": "MORPHINT", "patterns": [[{"MORPH": {"INTERSECTS": ["Tense=Past", "Number=Sing"]}}]]}], "annotated")
add_case("A11", [{"key": "IOB", "patterns": [[{"ENT_IOB": "B"}, {"ENT_TYPE": "PERSON"}]]}], "annotated")
add_case("A12", [{"key": "IOB2", "patterns": [[{"ENT_IOB": 3}, {"ENT_TYPE": {"IN": ["ORG", "GPE"]}}]]}], "annotated")
add_case("A13", [{"key": "POSC", "patterns": [[{"POS": "PROPN", "OP": "+"}]]}], "annotated")
add_case("A14", [{"key": "SEQ", "patterns": [[{"POS": "VERB"}, {"POS": {"IN": ["ADV", "NOUN", "NUM"]}}]]}], "annotated")
add_case("A15", [{"key": "LEM", "patterns": [[{"LEMMA": {"IN": ["be", "have", "run", "buy"]}}]]}], "annotated")
add_case("A16", [{"key": "MISSING", "patterns": [[{"POS": "NOUN"}]]}], "blank", allow_missing=True)

# --- shape / norm / prefix --------------------------------------------------
add_case("S01", [{"key": "SHAPE", "patterns": [[{"SHAPE": "Xxxxx"}]]}], "all")
add_case("S02", [{"key": "SHAPE2", "patterns": [[{"SHAPE": {"IN": ["Xxx", "Xxxxxx"]}}]]}], "all")
add_case("S03", [{"key": "NORM", "patterns": [[{"NORM": "world"}]]}], "all")
add_case("S04", [{"key": "NORM2", "patterns": [[{"NORM": {"IN": ["new york", "hello"]}}]]}], "all")

# --- fuzzy ------------------------------------------------------------------
add_case("U01", [{"key": "FUZZ", "patterns": [[{"LOWER": {"FUZZY": "hop"}}]]}])
add_case("U02", [{"key": "FUZZ1", "patterns": [[{"LOWER": {"FUZZY1": "hop"}}]]}])
add_case("U03", [{"key": "FUZZ2", "patterns": [[{"LOWER": {"FUZZY2": "hop"}}]]}])
add_case("U04", [{"key": "FUZZ0", "patterns": [[{"LOWER": {"FUZZY0": "hop"}}]]}])
add_case("U05", [{"key": "FUZZIN", "patterns": [[{"LOWER": {"FUZZY": {"IN": ["hop", "cat"]}}}]]}])
add_case("U06", [{"key": "FUZZ3", "patterns": [[{"ORTH": {"FUZZY3": "world"}}]]}], "all")
add_case("U07", [{"key": "FUZZLONG", "patterns": [[{"LOWER": {"FUZZY": "quick"}}]]}])
add_case("U08", [{"key": "FUZZNEST", "patterns": [[{"LOWER": {"FUZZY1": {"IN": ["helo", "wrld"]}}}]]}])

# --- overlapping / ordering / multi-key -------------------------------------
add_case("O01", [{"key": "K1", "patterns": [[{"ORTH": "a"}]]}, {"key": "K2", "patterns": [[{"ORTH": "a"}, {"ORTH": "b"}]]}])
add_case("O02", [{"key": "K2", "patterns": [[{"ORTH": "a"}, {"ORTH": "b"}]]}, {"key": "K1", "patterns": [[{"ORTH": "a"}]]}])
add_case("O03", [{"key": "G", "patterns": [[{"ORTH": "a"}, {"ORTH": "b", "OP": "?"}, {"ORTH": "c", "OP": "?"}]]}])
add_case("O04", [{"key": "X", "patterns": [[{"ORTH": "b"}, {"ORTH": "b", "OP": "?"}]]}, {"key": "Y", "patterns": [[{"ORTH": "b"}]]}], "all")
add_case("O05", [{"key": "S", "patterns": [[{"ORTH": "ok"}]]}], "all")
add_case("O06", [{"key": "DUP", "patterns": [[{"ORTH": "world"}]]}, {"key": "DUP", "patterns": [[{"ORTH": "Apple"}]]}], "all")
add_case("O07", [{"key": "GREEDY_F", "patterns": [[{"ORTH": {"IN": ["The", "quick", "brown"]}}, {"ORTH": "quick", "OP": "*"}]], "greedy": "FIRST"}])
add_case("O08", [{"key": "GREEDY_L", "patterns": [[{"ORTH": {"IN": ["The", "quick", "brown"]}}, {"ORTH": "quick", "OP": "*"}]], "greedy": "LONGEST"}])
add_case("O09", [{"key": "GF2", "patterns": [[{"ORTH": {"IN": ["The", "cat", "dog"]}}, {"ORTH": {"IN": ["cat", "sat", "dog", "barked"]}, "OP": "?"}]], "greedy": "FIRST"}])
add_case("O10", [{"key": "GL2", "patterns": [[{"ORTH": {"IN": ["The", "cat", "dog"]}}, {"ORTH": {"IN": ["cat", "sat", "dog", "barked"]}, "OP": "?"}]], "greedy": "LONGEST"}])
add_case("O11", [{"key": "A", "patterns": [[{"ORTH": "The"}, {"ORTH": "cat"}]]}, {"key": "B", "patterns": [[{"ORTH": "cat"}, {"ORTH": "sat"}]], "greedy": "FIRST"}])
add_case("O12", [{"key": "EMPTY", "patterns": [[{"ORTH": "zzzzz"}]]}], "all")
add_case("O13", [{"key": "GF3", "patterns": [[{"ORTH": {"IN": ["delete", "duplicated"]}}, {"ORTH": "the", "OP": "*"}]], "greedy": "FIRST"}])
add_case("O14", [{"key": "GL3", "patterns": [[{"ORTH": {"IN": ["delete", "duplicated"]}}, {"ORTH": "the", "OP": "*"}]], "greedy": "LONGEST"}])
add_case("O15", [{"key": "SF", "patterns": [[{"ORTH": "b", "OP": "*"}]], "greedy": "FIRST"}])
add_case("O16", [{"key": "SL", "patterns": [[{"ORTH": "b", "OP": "*"}]], "greedy": "LONGEST"}])
add_case("O17", [{"key": "QF", "patterns": [[{"ORTH": "b", "OP": "?"}]], "greedy": "FIRST"}])
add_case("O18", [{"key": "QL", "patterns": [[{"ORTH": "b", "OP": "?"}]], "greedy": "LONGEST"}])

# --- Span matching ----------------------------------------------------------
span_cases = []
for name in ["b02", "b05"]:
    text = next(d["text"] for d in docs if d["name"] == name)
    doc = nlp(text)
    for span in [doc[1:4], doc[0:2]]:
        m = Matcher(V)
        m.add("SP", [[{"ORTH": "b"}], [{"ORTH": "b"}, {"ORTH": "b"}], [{"ORTH": "hop"}]])
        matches = m(span)
        span_cases.append({
            "doc": name,
            "span": [span.start, span.end],
            "matches": [[int(mid), int(s), int(e)] for (mid, s, e) in matches],
        })

# --- rejects (inputs Python rejects; Rust must also reject) -----------------
reject_cases = []


def add_reject(cid, key, patterns, validate=True, greedy=None):
    m = Matcher(V, validate=validate)
    try:
        kwargs = {"greedy": greedy} if greedy else {}
        m.add(key, patterns, **kwargs)
        code = None  # accepted
    except Exception as e:
        code = error_code(e)
    reject_cases.append({"id": cid, "key": key, "patterns": patterns, "validate": validate, "greedy": greedy, "code": code})


add_reject("R01", "X", [[{"LOWER_": "hello"}]])
add_reject("R02", "X", [[{"POS_": "NOUN"}]])
add_reject("R03", "X", [[{"FOO": "bar"}]])
add_reject("R04", "X", [[{"IS_ALPHA": 1}]])
add_reject("R05", "X", [[{"ORTH": "a", "OP": "1"}]])
add_reject("R06", "X", [[{"ORTH": "a", "OP": "{5,3}"}]], validate=False)
add_reject("R07", "X", [[{"ORTH": "a", "OP": "{x}"}]])
add_reject("R08", "X", [[{"ORTH": "a", "OP": "{3,x}"}]])
add_reject("R09", "X", [[{"ORTH": "a", "OP": "**"}]])
add_reject("R10", "X", [[]])
add_reject("R11", "X", [[{"ORTH": 123.5}]])
add_reject("R12", "X", [[[{"ORTH": "a"}]]])
add_reject("R13", "X", [[{"ORTH": "a"}]], greedy="MEDIAN")
add_reject("R14", "X", [[{"LENGTH": {">": "abc"}}]])
add_reject("R15", "X", [[{"LOWER": {"IN": [1, 2]}}]])
add_reject("R16", "X", [[{"ENT_IOB": "X"}]])
add_reject("R17", "X", [[{"ORTH": {"STARTSWITH": "a"}}]])
add_reject("R18", 92, [[{"ORTH": "a"}]])  # valid: int keys are fine
add_reject("R19", -5, [[{"ORTH": "a"}]])
add_reject("R20", "X", [])
add_reject("R21", "X", [[{"LOWER": {"IN": ["a"]}, "OP": "!"}], [{"IS_SENT_START": True}]])

# accepted with validate=False (int value for ORTH): Rust must accept too
accept_novalidate = [
    {"id": "NV01", "key": "X", "patterns": [[{"ORTH": 123}]]},
    {"id": "NV02", "key": "X", "patterns": [[{"IS_ALPHA": 1}]]},
    {"id": "NV03", "key": "X", "patterns": [[{"PREFIX": "Ap"}, {"SUFFIX": "le"}]]},
]
for spec in accept_novalidate:
    m = Matcher(V, validate=False)
    try:
        m.add(spec["key"], spec["patterns"])
        spec["code"] = None
    except Exception as e:
        spec["code"] = error_code(e)
    # run over all blank docs for the accepted ones
    spec["matches"] = {}
    if spec["code"] is None:
        for name in blank_names:
            text = next(d["text"] for d in docs if d["name"] == name)
            doc = nlp(text)
            try:
                matches = m(doc)
                spec["matches"][name] = [[int(mid), int(s), int(e)] for (mid, s, e) in matches]
            except Exception as e:
                spec["matches"][name] = error_code(e)

# ---------------------------------------------------------------- phrase matcher
phrase_cases = []


def add_phrase_case(cid, attr, rules, docs_group="blank"):
    case = {
        "id": cid,
        "attr": attr,
        "rules": [],
        "docs": docs_group,
        "matches": {},
    }
    pm = PhraseMatcher(V, attr=attr)
    for k, phrases in rules:
        specs = []
        for t in phrases:
            d = nlp(t)
            stop_lowers = sorted({x.lower_ for x in d if x.is_stop})
            specs.append(dump_doc(d, "", stop_lowers))
        case["rules"].append({"key": k, "phrases": specs})
        pm.add(k, [nlp(t) for t in phrases])
    doc_names = {"blank": blank_names, "annotated": annotated_names, "all": blank_names + annotated_names}[docs_group]
    for name in doc_names:
        text = next(d["text"] for d in docs if d["name"] == name)
        doc = sm(text) if name.startswith("a") else nlp(text)
        case["matches"][name] = [[int(mid), int(s), int(e)] for (mid, s, e) in pm(doc)]
    phrase_cases.append(case)


add_phrase_case("P01", "ORTH", [("NYC", ["New York"])])
add_phrase_case("P02", "ORTH", [("alpha", ["New York"]), ("zeta", ["New York"]), ("mid", ["New York"])])
add_phrase_case("P03", "LOWER", [("APPLE", ["Apple", "APPLE"]), ("HELLO", ["Hello World", "world"])], "all")
add_phrase_case("P04", "ORTH", [("GPE", ["New York City"]), ("CITY", ["York City"]), ("WORLD", ["hello world"])], "all")
add_phrase_case("P05", "ORTH", [("CEO", ["Tim Cook"]), ("ORG", ["Apple", "Google", "Amazon", "Microsoft"])], "all")
add_phrase_case("P06", "ORTH", [("PROD", ["Vision Pro 2"]), ("EV", ["Vision Pro"])])
add_phrase_case("P07", "ORTH", [("DOG", ["the lazy dog", "the quick brown fox"])], "all")
add_phrase_case("P08", "ORTH", [("SINGLE", ["x"]), ("DOUBLE", ["x"])])
add_phrase_case("P09", "ORTH", [("PI", ["naive cafe"])])
add_phrase_case("P10", "TEXT", [("T", ["Apple Inc."])], "all")
add_phrase_case("P11", "ORTH", [("PUNCT", ["D.C.", "$1 billion", "+1"])], "all")
add_phrase_case("P12", "ORTH", [("EMPTY", [])])

# removal behavior: add, match, remove, re-match
phrase_remove_cases = []
for rid, attr, rules, remove_key in [
    ("PR01", "ORTH", [("A", ["New York"]), ("B", ["New York", "New York City"])], "A"),
    ("PR02", "ORTH", [("A", ["b", "b b"]), ("B", ["b"])], "B"),
    ("PR03", "ORTH", [("A", ["hello world"]), ("B", ["hello world", "hello"])], "A"),
]:
    pm = PhraseMatcher(V, attr=attr)
    rules_full = []
    for k, phrases in rules:
        specs = []
        for t in phrases:
            d = nlp(t)
            stop_lowers = sorted({x.lower_ for x in d if x.is_stop})
            specs.append(dump_doc(d, "", stop_lowers))
        rules_full.append({"key": k, "phrases": specs})
        pm.add(k, [nlp(t) for t in phrases])
    probe_text = "b New York City hello world hello"
    probe = nlp(probe_text)
    stop_lowers = sorted({x.lower_ for x in probe if x.is_stop})
    probe_spec = dump_doc(probe, "", stop_lowers)
    before = [[int(mid), int(s), int(e)] for (mid, s, e) in pm(probe)]
    pm.remove(remove_key)
    after = [[int(mid), int(s), int(e)] for (mid, s, e) in pm(probe)]
    try:
        pm.remove(remove_key)
        re_err = None
    except Exception as e:
        re_err = error_code(e)
    phrase_remove_cases.append({
        "id": rid, "rules": rules_full,
        "remove": remove_key, "probe": probe_spec,
        "before": before, "after": after, "re_remove_error": re_err,
    })

# ---------------------------------------------------------------- entityruler-style msgpack round trip
ruler_patterns = [
    {"label": "ORG1", "pattern": [{"ORTH": "Apple"}]},
    {"label": "ORG2", "pattern": "Google"},
    {"label": "PROD", "pattern": [{"LOWER": "vision"}, {"ORTH": "Pro"}, {"ORTH": {"IN": ["Pro", "2"]}, "OP": "?"}]},
    {"label": "PERSON", "pattern": [{"ENT_IOB": "B", "ENT_TYPE": "PERSON"}, {"ENT_IOB": "I", "ENT_TYPE": "PERSON"}]},
]
msgpack_bytes = srsly.msgpack_dumps({"patterns": ruler_patterns})
(FIXTURES / "entityruler_patterns.msgpack").write_bytes(msgpack_bytes)

# ground truth matches for the ruler patterns over annotated docs (EntityRuler token-matcher path)
ruler_matches = {}
m = Matcher(V, validate=False)
for entry in ruler_patterns:
    pat = entry["pattern"]
    if isinstance(pat, str):
        continue  # phrase pattern handled by the phrase matcher, not here
    m.add(entry["label"], [pat])
for name in annotated_names + blank_names[:6]:
    text = next(d["text"] for d in docs if d["name"] == name)
    doc = sm(text) if name.startswith("a") else nlp(text)
    try:
        ruler_matches[name] = [[int(mid), int(s), int(e)] for (mid, s, e) in m(doc)]
    except Exception as e:
        ruler_matches[name] = error_code(e)

# ---------------------------------------------------------------- dump
out = {
    "span_cases": span_cases,
    "reject_cases": reject_cases,
    "accept_novalidate": accept_novalidate,
    "phrase_cases": phrase_cases,
    "phrase_remove_cases": phrase_remove_cases,
    "entityruler_matches": ruler_matches,
    "blank_names": blank_names,
    "annotated_names": annotated_names,
}
(FIXTURES / "matcher_cases.json").write_text(json.dumps(out, ensure_ascii=False))
(FIXTURES / "matcher_rules.json").write_text(json.dumps(cases, ensure_ascii=False))
print(f"cases: {len(cases)} matcher cases, {len(phrase_cases)} phrase cases, "
      f"{len(reject_cases)} rejects, {len(span_cases)} span cases")
n_pattern_sets = len(cases) + len(phrase_cases) + len(reject_cases) + len(phrase_remove_cases)
print(f"total pattern sets: {n_pattern_sets}")
