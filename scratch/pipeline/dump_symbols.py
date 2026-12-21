import json
from pathlib import Path
import srsly
FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-pipeline/tests/fixtures")
MODEL = Path("/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0")

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
nlp = spacy.load("en_core_web_sm")
vocab = nlp.vocab

# canonical morph strings for every MORPH attr in the attribute ruler patterns
pats = srsly.read_msgpack(MODEL / "attribute_ruler/patterns")
canon = {}
for p in pats:
    m = p["attrs"].get("MORPH")
    if m is not None:
        key = vocab.morphology.add(m)   # canonical hash
        canon[m] = vocab.strings[key]   # canonical string
(FIXTURES / "morph_canonical.json").write_text(json.dumps(canon, indent=1, ensure_ascii=False))
print("canonical morph mappings:", len(canon))

# string hashes for a sample of strings (hashing parity fixture for spacy-strings)
from spacy.strings import StringStore
sample = ["", " ", "hello", "Hello", "NOUN", "nsubj", "root", "_", "foxes", "New York",
          "PunctType=Peri", "Number=Sing|Person=Three|Tense=Pres|VerbForm=Fin", "1e-08", "€",
          "𝕏", "café", "naïve", "\t", "\n", "  ", "VERSIONNAGE",
          "noun", "verb", "adj", "propn", "num", "det", "aux", "space", "eol",
          "part", "pron", "adp", "punct", "intj", "conj", "sbrd"] + \
         [t for t in vocab.strings][:100]
out = {}
st = StringStore()
for s in sample:
    out[s if s else "<empty>"] = st.add(s)
(FIXTURES / "string_hashes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("string hash samples:", len(out))

# tag_map equivalent: the attribute ruler rules effectively ARE the tag map; also dump
# the tagger label list with their POS/morph as Python would derive via tag_map defaults? 
# v3 has no tag_map.json; skip. Dump tagger/parser/ner label lists from meta instead.
meta = json.loads((MODEL / "meta.json").read_text())
(FIXTURES / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print("meta ok")
