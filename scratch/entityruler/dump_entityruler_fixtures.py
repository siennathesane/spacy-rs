"""Dump Python ground-truth fixtures for the spacy-pipeline EntityRuler port.

Run with the venv python: .venv/bin/python -I scratch/entityruler/dump_entityruler_fixtures.py
Writes (all under crates/spacy-pipeline/tests/fixtures/):
  entityruler_docs.json      doc corpus (words/spaces + pre-existing ents)
  entityruler_cases.json     pattern cases + match/ent ground truth
  entityruler_model/cfg      Python to_disk directory output (component dir format)
  entityruler_model/patterns.jsonl
  entityruler_serialized.msgpack  Python to_bytes output (srsly msgpack dict)
  entityruler_set_order.json CPython set iteration order fuzz cases
  entityruler_labels.json    patterns/labels/ent_ids introspection per case
"""
import json
import random
from pathlib import Path

import srsly
import spacy

assert spacy.__version__ == "3.8.21", f"version pin: {spacy.__version__}"

VENV = Path("/Users/sienna/Development/spacy-rs/.venv")
MODEL = VENV / "lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-pipeline/tests/fixtures")
FIXTURES.mkdir(parents=True, exist_ok=True)
(FIXTURES / "entityruler_model").mkdir(exist_ok=True)

from spacy.pipeline.entityruler import EntityRuler  # noqa: E402
from spacy.tokens import Doc, Span  # noqa: E402

nlp = spacy.blank("en")
sm = spacy.load(MODEL)


def rebuild(vocab, words, spaces, pre_ents):
    """Deterministic doc reconstruction: identical to the Rust replay path
    (Doc::from_words_spaces + set_ents)."""
    d = Doc(vocab, words=words, spaces=spaces)
    if pre_ents:
        d.ents = [Span(d, s, e, label=lbl) for (lbl, s, e) in pre_ents]
    return d


# ------------------------------------------------------------------ corpus
docs = {}      # fixture records
corpus = {}    # name -> rebuilt doc (not serialized)

BLANK_TEXTS = {
    "b_apple": "Apple is hiring in London. Tim Cook is the CEO.",
    "b_overlap": "San Francisco is nice. new york city is nice",
    "b_chain": "a b c d e",
    "b_tie": "Apple pie",
    "b_ids": "Berlin Paris Rome",
    "b_opt": "q x",
    "b_hello": "hello world now",
    "b_lower": "new york and APPLE and New York",
    "b_dupe": "Apple Apple",
    "b_sep": "Berlin now",
}
for name, text in BLANK_TEXTS.items():
    d = nlp(text)
    docs[name] = {
        "name": name,
        "vocab": "blank",
        "text": text,
        "words": [t.text for t in d],
        "spaces": [bool(t.whitespace_) for t in d],
        "pre_ents": [],
    }
    corpus[name] = rebuild(nlp.vocab, docs[name]["words"], docs[name]["spaces"], [])

SM_TEXTS = {
    "s_apple": "Apple is looking at buying U.K. startup for $1 billion.",
    "s_tim": "Tim Cook visited New York City on Tuesday morning.",
}
for name, text in SM_TEXTS.items():
    d = sm(text)
    pre = [[e.label_, e.start, e.end] for e in d.ents]
    docs[name] = {
        "name": name,
        "vocab": "sm",
        "text": text,
        "words": [t.text for t in d],
        "spaces": [bool(t.whitespace_) for t in d],
        "pre_ents": pre,
    }
    corpus[name] = rebuild(sm.vocab, docs[name]["words"], docs[name]["spaces"], pre)

srsly.write_json(FIXTURES / "entityruler_docs.json", list(docs.values()))

# ------------------------------------------------------------------- cases
def run_case(name, *, patterns, doc_names, config=None):
    """Build a ruler over the docs' vocab, run over freshly rebuilt docs,
    record ground truth: raw matcher emission, final sorted matches, doc.ents.
    All docs of a case must share one vocab (Span label E084 requires the
    label hash to live in the doc's StringStore)."""
    config = config or {}
    vocabs = {docs[dn]["vocab"] for dn in doc_names}
    assert len(vocabs) == 1, f"case {name} mixes vocabs: {vocabs}"
    case_nlp = nlp if vocabs == {"blank"} else sm
    ruler = EntityRuler(
        case_nlp,
        name=name,
        phrase_matcher_attr=config.get("phrase_matcher_attr"),
        validate=config.get("validate", False),
        overwrite_ents=config.get("overwrite_ents", False),
        ent_id_sep=config.get("ent_id_sep", "||"),
    )
    ruler.add_patterns(patterns)
    ents_out = {}
    matches = {}
    for dn in doc_names:
        d = rebuild(case_nlp.vocab, docs[dn]["words"], docs[dn]["spaces"], docs[dn]["pre_ents"])
        d = ruler(d)
        ents_out[dn] = [[e.label_, e.start, e.end, e.kb_id_, e.id_] for e in d.ents]
        d = rebuild(case_nlp.vocab, docs[dn]["words"], docs[dn]["spaces"], docs[dn]["pre_ents"])
        raw = list(ruler.matcher(d)) + list(ruler.phrase_matcher(d))
        final = ruler.match(d)
        matches[dn] = {
            "raw": [[m[0], m[1], m[2]] for m in raw],
            "final": [[m[0], m[1], m[2]] for m in final],
        }
    return {
        "name": name,
        "vocab": vocabs.pop(),
        "config": {
            "phrase_matcher_attr": config.get("phrase_matcher_attr"),
            "validate": config.get("validate", False),
            "overwrite_ents": config.get("overwrite_ents", False),
            "ent_id_sep": config.get("ent_id_sep", "||"),
        },
        "patterns": patterns,
        "docs": doc_names,
        "ents": ents_out,
        "matches": matches,
    }


cases = []

# C1: single-token string (phrase) patterns
cases.append(run_case(
    "phrase_single",
    patterns=[
        {"label": "ORG", "pattern": "Apple"},
        {"label": "GPE", "pattern": "London"},
    ],
    doc_names=["b_apple", "b_tie"],
))

# C2: token-dict patterns (multi-token + single)
cases.append(run_case(
    "token_dict",
    patterns=[
        {"label": "GPE", "pattern": [{"LOWER": "san"}, {"LOWER": "francisco"}]},
        {"label": "ORG", "pattern": [{"ORTH": "Apple"}]},
        {"label": "PERSON", "pattern": [{"ORTH": "Tim"}, {"ORTH": "Cook"}]},
    ],
    doc_names=["b_apple", "b_overlap"],
))

# C3: IN / NOT_IN value operators
cases.append(run_case(
    "in_not_in",
    patterns=[
        {"label": "CAPITAL", "pattern": [{"LOWER": {"IN": ["berlin", "paris"]}}]},
        {"label": "NOT_ROME", "pattern": [{"LOWER": {"NOT_IN": ["rome"]}, "IS_TITLE": True}]},
    ],
    doc_names=["b_ids", "b_apple"],
))

# C4: overlap resolution (longest first, then earliest start; ORTH phrase no-match)
cases.append(run_case(
    "overlap_longest",
    patterns=[
        {"label": "SHORT", "pattern": "Francisco"},
        {"label": "LONG", "pattern": "San Francisco"},
        {"label": "LEFT", "pattern": "new"},
        {"label": "RIGHT", "pattern": [{"ORTH": "york"}, {"ORTH": "city"}]},
        {"label": "MID", "pattern": "York City"},
    ],
    doc_names=["b_overlap"],
))

# C5: same-length overlap at different starts
cases.append(run_case(
    "overlap_same_length",
    patterns=[
        {"label": "AB", "pattern": [{"ORTH": "a"}, {"ORTH": "b"}, {"ORTH": "c"}]},
        {"label": "BC", "pattern": [{"ORTH": "b"}, {"ORTH": "c"}, {"ORTH": "d"}]},
        {"label": "XY", "pattern": "c d e"},
    ],
    doc_names=["b_chain"],
))

# C6: same-span different-label ties (CPython set iteration order decides)
TIE_PATTERNS = [
    {"label": "AAA", "pattern": [{"ORTH": "Apple"}]},
    {"label": "BBB", "pattern": [{"ORTH": "Apple"}]},
    {"label": "CCC", "pattern": [{"ORTH": "Apple"}]},
    {"label": "DDD", "pattern": [{"ORTH": "Apple"}]},
    {"label": "EEE", "pattern": [{"ORTH": "Apple"}]},
]
cases.append(run_case("tie_order_a", patterns=TIE_PATTERNS, doc_names=["b_tie"]))
cases.append(run_case(
    "tie_order_b",
    patterns=TIE_PATTERNS[2:] + TIE_PATTERNS[:2],  # CCC DDD EEE AAA BBB
    doc_names=["b_tie"],
))

# C7/C8: overwrite_ents False/True over sm NER ents
SM_RULER_PATTERNS = [
    {"label": "RULE_ORG", "pattern": [{"ORTH": "Apple"}]},
    {"label": "RULE_GPE", "pattern": [{"LOWER": "new"}, {"LOWER": "york"}, {"LOWER": "city"}]},
    {"label": "RULE_TUESDAY", "pattern": [{"LOWER": "tuesday"}]},
]
cases.append(run_case(
    "overwrite_false",
    patterns=SM_RULER_PATTERNS,
    doc_names=["s_apple", "s_tim"],
    config={"overwrite_ents": False},
))
cases.append(run_case(
    "overwrite_true",
    patterns=SM_RULER_PATTERNS,
    doc_names=["s_apple", "s_tim"],
    config={"overwrite_ents": True},
))

# C9: patterns with "id" (label stripped from ent label; id carried separately)
cases.append(run_case(
    "pattern_ids",
    patterns=[
        {"label": "GPE", "pattern": "Berlin", "id": "berlin-1"},
        {"label": "GPE", "pattern": "Paris", "id": "paris-2"},
        {"label": "PLAIN", "pattern": "Rome"},
        {"label": "GPE", "pattern": [{"ORTH": "London"}], "id": "london-3"},
    ],
    doc_names=["b_ids", "b_apple"],
))

# C10: custom ent_id_sep + label containing the default sep under sep="~"
cases.append(run_case(
    "ent_id_sep_tilde",
    patterns=[
        {"label": "GPE", "pattern": "Berlin", "id": "ber"},
        {"label": "GPE||manual", "pattern": "Rome"},
    ],
    doc_names=["b_sep", "b_ids"],
    config={"ent_id_sep": "~"},
))

# C11: phrase_matcher_attr="LOWER"
cases.append(run_case(
    "phrase_attr_lower",
    patterns=[
        {"label": "CITY", "pattern": "New York"},
        {"label": "CORP", "pattern": "APPLE"},
    ],
    doc_names=["b_lower"],
    config={"phrase_matcher_attr": "LOWER"},
))

# C12: zero-length matches excluded (OP "?")
cases.append(run_case(
    "op_optional",
    patterns=[
        {"label": "OPT", "pattern": [{"ORTH": "q"}, {"OP": "?"}]},
    ],
    doc_names=["b_opt"],
))

# C13: partial-overlap replacement (overwrite both ways)
cases.append(run_case(
    "partial_overlap_replace",
    patterns=[{"label": "PAIR", "pattern": [{"ORTH": "world"}, {"ORTH": "now"}]}],
    doc_names=["b_hello"],
    config={"overwrite_ents": True},
))

# C14: duplicate identical patterns (dedup before set)
cases.append(run_case(
    "duplicate_patterns",
    patterns=[
        {"label": "DUP", "pattern": "Apple"},
        {"label": "DUP", "pattern": "Apple"},
        {"label": "DUP2", "pattern": [{"ORTH": "Apple"}]},
    ],
    doc_names=["b_dupe"],
))

srsly.write_json(FIXTURES / "entityruler_cases.json", cases)

# ------------------------------------------- introspection (labels/ent_ids)
labels = {}
for c in cases:
    r = EntityRuler(
        nlp,
        phrase_matcher_attr=c["config"]["phrase_matcher_attr"],
        validate=c["config"]["validate"],
        overwrite_ents=c["config"]["overwrite_ents"],
        ent_id_sep=c["config"]["ent_id_sep"],
    )
    r.add_patterns(c["patterns"])
    labels[c["name"]] = {
        "patterns": r.patterns,
        "labels": sorted(r.labels),
        "ent_ids": sorted(r.ent_ids),
        "len": len(r),
    }
srsly.write_json(FIXTURES / "entityruler_labels.json", labels)

# ---------------------------------------------- model dir (to_disk format)
disk_ruler = EntityRuler(nlp, overwrite_ents=True, ent_id_sep="~")
disk_patterns = [
    {"label": "GPE", "pattern": [{"LOWER": "san"}, {"LOWER": "francisco"}], "id": "sf-ca"},
    {"label": "ORG", "pattern": "Apple"},
    {"label": "FOOD", "pattern": [{"ORTH": "pie"}]},
    {"label": "LANG", "pattern": "Rust"},
]
disk_ruler.add_patterns(disk_patterns)
disk_ruler.to_disk(str(FIXTURES / "entityruler_model"))
disk_case = run_case(
    "disk_model",
    patterns=disk_patterns,
    doc_names=["b_overlap", "b_apple", "b_tie"],
    config={"overwrite_ents": True, "ent_id_sep": "~"},
)
srsly.write_json(FIXTURES / "entityruler_disk_case.json", disk_case)

# --------------------------------------- serialized (to_bytes, msgpack dict)
bytes_ruler = EntityRuler(nlp, overwrite_ents=False, phrase_matcher_attr="LOWER")
bytes_patterns = [
    {"label": "TOKEN_PAT", "pattern": [{"LOWER": "london"}], "id": "lon-id"},
    {"label": "PHRASE_PAT", "pattern": "Apple"},
    {"label": "TOKEN_PAT", "pattern": [{"ORTH": "Rome"}]},
]
bytes_ruler.add_patterns(bytes_patterns)
blob = bytes_ruler.to_bytes()
(FIXTURES / "entityruler_serialized.msgpack").write_bytes(blob)

# ground truth AFTER from_bytes (captures the v3.8.21 phrase-drop quirk:
# from_bytes rebuilds an empty PhraseMatcher, so phrase patterns vanish)
reloaded = EntityRuler(nlp, phrase_matcher_attr="LOWER")
reloaded.from_bytes(blob)
ents_out = {}
matches = {}
for dn in ["b_apple", "b_ids"]:
    d = reloaded(corpus[dn])
    ents_out[dn] = [[e.label_, e.start, e.end, e.kb_id_, e.id_] for e in d.ents]
    raw = list(reloaded.matcher(d)) + list(reloaded.phrase_matcher(d))
    final = reloaded.match(d)
    matches[dn] = {
        "raw": [[m[0], m[1], m[2]] for m in raw],
        "final": [[m[0], m[1], m[2]] for m in final],
    }
srsly.write_json(FIXTURES / "entityruler_bytes_case.json", {
    "patterns": bytes_patterns,
    "config": {"phrase_matcher_attr": "LOWER", "overwrite_ents": False, "ent_id_sep": "||"},
    "docs": ["b_apple", "b_ids"],
    "ents": ents_out,
    "matches": matches,
    # the reloaded ruler's own state (attr/overwrite/sep are also restored)
    "reloaded_state": {
        "phrase_matcher_attr": reloaded.phrase_matcher_attr,
        "overwrite": reloaded.overwrite,
        "ent_id_sep": reloaded.ent_id_sep,
        "n_matcher_keys": len(reloaded.matcher),
        "n_phrase_keys": len(reloaded.phrase_matcher),
        "patterns": reloaded.patterns,
    },
})

# ground truth for the matcher crate's entityruler_patterns.msgpack fixture
# (same to_bytes format, shared across crates)
matcher_fixture_path = VENV.parent.parent.parent / "Development/spacy-rs/crates/spacy-matcher/tests/fixtures/entityruler_patterns.msgpack"
mf = EntityRuler(nlp)
mf.from_bytes(matcher_fixture_path.read_bytes())
mf_ents = {}
mf_matches = {}
for dn in ["b_apple", "b_tie"]:
    d = mf(rebuild(nlp.vocab, docs[dn]["words"], docs[dn]["spaces"], []))
    mf_ents[dn] = [[e.label_, e.start, e.end, e.kb_id_, e.id_] for e in d.ents]
    d = rebuild(nlp.vocab, docs[dn]["words"], docs[dn]["spaces"], [])
    raw = list(mf.matcher(d)) + list(mf.phrase_matcher(d))
    mf_matches[dn] = {
        "raw": [[m[0], m[1], m[2]] for m in raw],
        "final": [[m[0], m[1], m[2]] for m in mf.match(d)],
    }
srsly.write_json(FIXTURES / "entityruler_matcher_fixture_case.json", {
    "source": "crates/spacy-matcher/tests/fixtures/entityruler_patterns.msgpack",
    "ents": mf_ents,
    "matches": mf_matches,
    "state": {
        "n_matcher_keys": len(mf.matcher),
        "n_phrase_keys": len(mf.phrase_matcher),
        "patterns": mf.patterns,
    },
})

# ------------------------------------------- CPython set iteration order fuzz
rng = random.Random(20261221)
real_hashes = []
for lbl in ["ORG", "GPE", "PERSON", "FOOD", "AAA", "BBB", "CCC", "DDD", "EEE",
            "DUP", "DUP2", "RULE_ORG", "RULE_GPE", "CAPITAL", "NOT_ROME", "X1", "X2"]:
    real_hashes.append(nlp.vocab.strings.add(lbl))
fuzz = []
for trial in range(150):
    n = rng.randint(1, 45)
    entries = []
    seen = set()
    for _ in range(n):
        if rng.random() < 0.5:
            key = rng.choice(real_hashes)
        else:
            key = rng.randrange(1 << 64)
        start = rng.randrange(0, 6)
        end = start + rng.randrange(1, 4)
        tup = (key, start, end)
        if tup in seen:
            continue
        seen.add(tup)
        entries.append(tup)
    # include some duplicates of earlier entries to exercise set dedup
    if entries and rng.random() < 0.5:
        entries.append(rng.choice(entries))
    order = [entries.index(t) for t in set(entries)]
    fuzz.append({
        "entries": [[k, s, e] for (k, s, e) in entries],
        "order": order,
    })
srsly.write_json(FIXTURES / "entityruler_set_order.json", fuzz)

print("fixtures written to", FIXTURES)
print("cases:", len(cases), "fuzz:", len(fuzz))
