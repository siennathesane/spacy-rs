"""Dump English tokenizer rule data from spaCy v3.8.21 into JSON files for the
Rust crate:
  - src/data/en_exceptions.json  (TOKENIZER_EXCEPTIONS, sorted keys, ORTH/NORM)
  - src/data/en_rules.json       (prefix/suffix/infix pieces + url pattern)
  - src/data/en_stop_words.json  (STOP_WORDS sorted)
  - tests/fixtures/composed_patterns.json (util.compile_*_regex outputs)
"""
import json
import os

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
import spacy.util
from spacy.lang.en import English
from spacy.lang.en.stop_words import STOP_WORDS
from spacy.lang.tokenizer_exceptions import URL_PATTERN

SCRATCH = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.abspath(os.path.join(SCRATCH, "..", "..", "crates", "spacy-tokenizer"))
DATA_DIR = os.path.join(CRATE, "src", "data")
FIX_DIR = os.path.join(CRATE, "tests", "fixtures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIX_DIR, exist_ok=True)

D = English.Defaults
print("prefixes:", len(D.prefixes), "suffixes:", len(D.suffixes), "infixes:", len(D.infixes))
print("token_match:", D.token_match)
assert D.token_match is None
assert D.url_match is not None

rules_json = {
    "prefixes": list(D.prefixes),
    "suffixes": list(D.suffixes),
    "infixes": list(D.infixes),
    "token_match": D.token_match,
    "url_pattern": URL_PATTERN,
}
with open(os.path.join(DATA_DIR, "en_rules.json"), "w", encoding="utf8") as f:
    json.dump(rules_json, f, ensure_ascii=False, indent=0, sort_keys=True)

# Exceptions from the live tokenizer (post update_exc + expand_exc).
nlp = spacy.blank("en")
rules = nlp.tokenizer.rules
ORTH_ID = spacy.symbols.ORTH  # 65
NORM_ID = spacy.symbols.NORM  # 67
exc = {}
for key, specs in rules.items():
    seq = []
    for spec in specs:
        assert set(spec.keys()) <= {ORTH_ID, NORM_ID}, (key, spec)
        seq.append([spec[ORTH_ID], spec.get(NORM_ID)])
    exc[key] = seq
print("exceptions:", len(exc))
with open(os.path.join(DATA_DIR, "en_exceptions.json"), "w", encoding="utf8") as f:
    json.dump(exc, f, ensure_ascii=False, indent=0, sort_keys=True)

stop = sorted(STOP_WORDS)
print("stop words:", len(stop))
with open(os.path.join(DATA_DIR, "en_stop_words.json"), "w", encoding="utf8") as f:
    json.dump(stop, f, ensure_ascii=False, indent=0)

# Composed regex strings (ground truth for the Rust composition unit test).
composed = {
    "prefix": spacy.util.compile_prefix_regex(D.prefixes).pattern,
    "suffix": spacy.util.compile_suffix_regex(D.suffixes).pattern,
    "infix": spacy.util.compile_infix_regex(D.infixes).pattern,
    "url": "(?u)" + URL_PATTERN,
}
with open(os.path.join(FIX_DIR, "composed_patterns.json"), "w", encoding="utf8") as f:
    json.dump(composed, f, ensure_ascii=False, indent=1)
print("composed prefix len:", len(composed["prefix"]))
print("wrote data files to", DATA_DIR)
