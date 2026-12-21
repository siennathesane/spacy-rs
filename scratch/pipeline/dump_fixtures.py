"""Dump Python ground-truth fixtures for the spacy-rs pipeline crate.

Run with the venv python: .venv/bin/python -I dump_fixtures.py
Writes into crates/spacy-pipeline/tests/fixtures/ and scratch/pipeline/.
"""
import json
import shutil
from pathlib import Path

import srsly

VENV = Path("/Users/sienna/Development/spacy-rs/.venv")
MODEL = VENV / "lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-pipeline/tests/fixtures")
SCRATCH = Path("/Users/sienna/Development/spacy-rs/scratch/pipeline")
FIXTURES.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- config
from confection import Config  # noqa: E402

cfg_text = (MODEL / "config.cfg").read_text()
shutil.copy(MODEL / "config.cfg", FIXTURES / "config.cfg")
cfg = Config().from_str(cfg_text)
(FIXTURES / "config_parsed.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
# Also dump the raw (non-interpolated) view for reference/debugging
cfg_raw = Config().from_str(cfg_text, interpolate=False)
(SCRATCH / "config_parsed_raw.json").write_text(json.dumps(cfg_raw, indent=1, ensure_ascii=False))
print("config sections:", len(cfg), "nlp.pipeline:", cfg["nlp"]["pipeline"], "disabled:", cfg["nlp"]["disabled"])

# interpolation check
import re  # noqa: E402

def find_refs(node, path=""):
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(find_refs(v, f"{path}.{k}"))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.extend(find_refs(v, f"{path}[{i}]"))
    elif isinstance(node, str) and "${" in node:
        out.append((path, node))
    return out

refs = find_refs(cfg)
print("unresolved refs after from_str:", refs[:10], "count:", len(refs))

# ------------------------------------------------- attribute ruler patterns
shutil.copy(MODEL / "attribute_ruler/patterns", FIXTURES / "attribute_ruler_patterns.msgpack")
pats = srsly.read_msgpack(MODEL / "attribute_ruler/patterns")
(FIXTURES / "attribute_ruler_patterns.json").write_text(json.dumps(pats, indent=1, ensure_ascii=False))
print("attribute ruler rules:", len(pats))

# ---------------------------------------- replay fixture: attribute ruler
# Build docs with given words+tags(+deps) and run the real attribute ruler.
import spacy  # noqa: E402
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.load("en_core_web_sm")
ar = nlp.get_pipe("attribute_ruler")

from spacy.tokens import Doc  # noqa: E402

def make_doc(words, spaces, tags=None, deps=None):
    doc = Doc(nlp.vocab, words=words, spaces=spaces)
    if tags:
        for t, tag in zip(doc, tags):
            t.tag_ = tag
    if deps:
        for t, dep in zip(doc, deps):
            t.dep_ = dep
    return doc

REPLAY = [
    # (words, spaces, tags, deps, note)
    (["I", "like", "foxes", "."], [True, True, True, False], ["PRP", "VBP", "NNS", "."], None, "tags only"),
    (["The", "New", "York", "Times"], [True, True, True, False], ["DT", "NNP", "NNP", "NNP"], None, "proper nouns"),
    (["running", "quickly"], [True, False], ["VBG", "RB"], None, "verbs/adverbs"),
    (["'", "Quoted", "''", "text", "''"], [False, True, False, True, False], ["``", "NNP", "''", "NN", "''"], None, "quotes"),
    (["New"], [False], ["NNP"], None, "single"),
    # with deps (DEP features in patterns)
    (["John", "'s", "car"], [True, True, False], ["NNP", "POS", "NN"], ["nsubj", "case", "dobj"], "with deps"),
    (["The", "cat", "sat", "on", "the", "mat"], [True] * 5 + [False], ["DT", "NN", "VBD", "IN", "DT", "NN"], ["det", "nsubj", "ROOT", "prep", "det", "pobj"], "full"),
    (["  "], [False], ["_SP"], None, "whitespace token"),
    (["3", "cats", "weren't"], [True, True, False], ["CD", "NNS", "VBD"], None, "numbers+contraction"),
    (["U.S.", "banks"], [True, False], ["NNP", "NNS"], None, "abbrev"),
]

def dump_ar(doc):
    out = []
    for t in doc:
        out.append({
            "text": t.text,
            "tag_": t.tag_,
            "pos_": t.pos_,
            "lemma_": t.lemma_,
            "morph_": str(t.morph),
            "dep_": t.dep_,
        })
    return out

replay_fixture = []
for words, spaces, tags, deps, note in REPLAY:
    doc = make_doc(words, spaces, tags, deps)
    before = dump_ar(doc)
    ar(doc)
    after = dump_ar(doc)
    replay_fixture.append({
        "note": note,
        "words": words,
        "spaces": spaces,
        "tags": tags,
        "deps": deps,
        "before": before,
        "after": after,
    })
(FIXTURES / "attribute_ruler_replay.json").write_text(json.dumps(replay_fixture, indent=1, ensure_ascii=False))
print("attribute ruler replay cases:", len(replay_fixture))

# ------------------------------------------------- lemmatizer replay
lemma_fixture = []
# (words, pos per token, morph per token ("" = unset), note)
lemma_cases = [
    (["foxes", "running", "geese", "mice", "better", "was", "cats"],
     ["NOUN", "VERB", "NOUN", "NOUN", "ADJ", "AUX", "NOUN"],
     ["Number=Plur", "VerbForm=Ger", "Number=Plur", "Number=Plur", "Degree=Cmp", "Tense=Past", "Number=Plur"],
     "regular+irregular"),
    (["New", "York"], ["PROPN", "PROPN"], ["", ""], "propn"),
    (["The", "cat"], ["DET", "NOUN"], ["Definite=Def|PronType=Art", "Number=Sing"], "base forms"),
    (["studies", "studying"], ["NOUN", "VERB"], ["Number=Sing", "VerbForm=Ger"], "suffix collisions"),
    (["met", "meeting"], ["VERB", "NOUN"], ["Tense=Past", "Number=Sing"], "verb/noun"),
    (["  ", "3.5"], ["SPACE", "NUM"], ["", ""], "space+num"),
    # regression set: EnglishLemmatizer.is_base_form lowering (the base-class
    # stub returns False; the en subclass lowercases uninflected paradigms)
    (["Second", "Russian"], ["ADJ", "ADJ"], ["Degree=Pos", "Degree=Pos"], "adj Degree=Pos -> lowered"),
    (["U.S.A."], ["NOUN"], ["Number=Sing"], "noun Number=Sing -> lowered"),
    (["‘", "”"], ["PUNCT", "PUNCT"], ["PunctSide=Ini|PunctType=Quot", "PunctSide=Fin|PunctType=Quot"], "curly quotes via punct rules"),
    # lowercase controls: lowered == original, hide the is_base_form bug
    (["butter"], ["NOUN"], [""], "lowercase control (no morph, rules path)"),
    (["look"], ["VERB"], ["VerbForm=Fin|Tense=Pres"], "VBP-style base form (no Number)"),
    (["looking"], ["VERB"], ["VerbForm=Fin|Tense=Pres|Number=Sing"], "inflected -> rules path"),
    (["better"], ["ADJ"], ["Degree=Cmp"], "comparative -> rules path"),
]
for words, poss, morphs, note in lemma_cases:
    doc = Doc(nlp.vocab, words=words, spaces=[True] * (len(words) - 1) + [False])
    for t, pos, morph in zip(doc, poss, morphs):
        t.pos_ = pos
        if morph:
            t.set_morph(morph)
    lem = nlp.get_pipe("lemmatizer")
    lemmas = []
    for t in doc:
        lemmas.append(lem.lemmatize(t))
    lemma_fixture.append({
        "note": note,
        "words": words,
        "pos": poss,
        "morph": morphs,
        "candidates": lemmas,
        "chosen": [lemmas[i][0] for i in range(len(words))],
    })
(FIXTURES / "lemmatizer_replay.json").write_text(json.dumps(lemma_fixture, indent=1, ensure_ascii=False))
print("lemmatizer replay cases:", len(lemma_fixture))

# ------------------------------------------------- lookups
def dump_lookups(path, name):
    data = srsly.msgpack_loads(Path(path).read_bytes())
    summary = {}
    for table, contents in data.items():
        if isinstance(contents, dict):
            items = list(contents.items())
            summary[table] = {"type": "dict", "len": len(contents), "sample": items[:5]}
        elif isinstance(contents, list):
            summary[table] = {"type": "list", "len": len(contents), "sample": contents[:5]}
        else:
            summary[table] = {"type": type(contents).__name__, "sample": str(contents)[:200]}
        print(f"{name} table {table}: {summary[table]['type']} len={summary[table]['len']}")
    return summary

vocab_lookups = dump_lookups(MODEL / "vocab/lookups.bin", "vocab")
lemma_lookups = dump_lookups(MODEL / "lemmatizer/lookups/lookups.bin", "lemmatizer")
(FIXTURES / "lookups_summary.json").write_text(json.dumps({
    "vocab": vocab_lookups,
    "lemmatizer": lemma_lookups,
}, indent=1, ensure_ascii=False))

# rule tables for the lemmatizer, dumped fully for the Rust unit test (big but compressible)
rules = srsly.msgpack_loads((MODEL / "lemmatizer/lookups/lookups.bin").read_bytes())
for tname, tval in rules.items():
    print("  dumping", tname, "->", f"lookups_{tname}.json")
    (SCRATCH / f"lookups_{tname}.json").write_text(json.dumps(tval, ensure_ascii=False))

# ------------------------------------------------- tokenizer file
tok_bytes = (MODEL / "tokenizer").read_bytes()
# NOTE: the tokenizer file is a SINGLE msgpass map (Language writes
# tokenizers' to_bytes output directly); values are already decoded objects.
tok_dump = srsly.msgpack_loads(tok_bytes)
print("tokenizer container keys:", list(tok_dump.keys()))
tok_json = FIXTURES / "tokenizer_state.json"
tok_json.write_text(json.dumps(tok_dump, indent=1, ensure_ascii=False))
shutil.copy(MODEL / "tokenizer", FIXTURES / "tokenizer_state.msgpack_container")
print("tokenizer patterns:")
print("  prefix:", repr(tok_dump.get("prefix_search")))
print("  suffix:", repr(tok_dump.get("suffix_search"))[:300])
print("  infix:", repr(tok_dump.get("infix_finditer"))[:300])
print("  token_match:", repr(tok_dump.get("token_match")))
print("  url_match:", repr(tok_dump.get("url_match")))
print("  faster_heuristics:", tok_dump.get("faster_heuristics"))
ex = tok_dump.get("exceptions", {})
print("  exceptions: type", type(ex), "len", len(ex))
print("  exceptions sample:", json.dumps(dict(list(ex.items())[:3]))[:600])

# ------------------------------------------------- vocab
strings = srsly.read_json(MODEL / "vocab/strings.json")
print("strings.json len:", len(strings), "sorted:", strings == sorted(strings))
shutil.copy(MODEL / "vocab/strings.json", SCRATCH / "strings.json")  # too big for fixtures

vectors_cfg = srsly.read_json(MODEL / "vocab/vectors.cfg")
print("vectors.cfg:", vectors_cfg)

# ------------------------------------------------- meta
shutil.copy(MODEL / "meta.json", FIXTURES / "meta.json")

# ------------------------------------------------- doc.to_json reference
text = "Hello world! My name is John Smith and I live in New York. I like foxes."
doc = nlp(text)
ref = doc.to_json()
(SCRATCH / "doc_to_json_reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False))
print("doc.to_json keys:", list(ref.keys()))
print("token attr keys:", list(ref["tokens"][0].keys()))
print(json.dumps(ref["tokens"][0], indent=1))
print("ents:", ref["ents"])
print("sents:", ref["sents"])

print("DONE")
