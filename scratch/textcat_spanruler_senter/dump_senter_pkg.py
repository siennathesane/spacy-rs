"""Builds a real trained senter package (spaCy 3.8.21, factory "senter",
the default Tagger.v2 model) and dumps it as a committed fixture package
plus Python's end-to-end sentence annotation for replay by the Rust
differential tests.

  .venv/bin/python -I scratch/textcat_spanruler_senter/dump_senter_pkg.py \
      crates/spacy-pipeline/tests/fixtures
"""
import json
import sys
from pathlib import Path

import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

from spacy.util import fix_random_seed  # noqa: E402
from spacy.training import Example  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

# Swedish: exercises the sv tokenizer + the enabled-senter pipeline shape
# (sv ships senter in [nlp] pipeline but DISABLED; the fixture package
# enables it).
TRAIN = [
    "Hon heter Anna. Han heter Björn.",
    "Det är en test! Vad heter du? Jag vet inte.",
    "Solen skiner idag.",
    "Vi ses imorgon, sa hon. Det stämmer.",
    "Ett, två, tre. Fyra, fem.",
    "Hej. Hej igen!",
    "Detta är en längre mening som bara har en slutpunkt.",
    "Är du hungrig? Nej, tack.",
]

PROBE = [
    "Hon heter Anna. Han heter Björn.",
    "Det är en test! Vad heter du? Jag vet inte.",
    "Solen skiner idag.",
    "Hej.",
    "",
    "Är du hungrig? Nej, tack. Vad blir det för middag?",
]

fix_random_seed(0)
nlp = spacy.blank("sv")
pipe = nlp.add_pipe("senter")


def make_examples():
    for text in TRAIN:
        ref = nlp.make_doc(text)
        # sentence starts: token 0 + after each . ! ?
        starts = [0]
        for i, token in enumerate(ref):
            if token.text in (".", "!", "?") and i + 1 < len(ref):
                starts.append(i + 1)
        for s in starts:
            ref[s].is_sent_start = True
        yield Example(nlp.make_doc(text), ref)


examples = list(make_examples())
pipe.initialize(lambda: examples, nlp=nlp)
from thinc.api import Adam  # noqa: E402

optimizer = Adam(0.001)
for _ in range(40):
    losses = {}
    pipe.update(examples, sgd=optimizer, losses=losses)
print("final loss:", losses)

pkg = OUT / "senter_sv_pkg"
nlp.to_disk(str(pkg))
nlp2 = spacy.load(str(pkg))
assert "senter" in nlp2.pipe_names, nlp2.pipe_names

docs_out = []
for text in PROBE:
    doc = nlp2(text)
    docs_out.append({
        "text": text,
        "n_tokens": len(doc),
        "is_sent_start": [
            None if t.is_sent_start is None else bool(t.is_sent_start)
            for t in doc
        ],
        "sents": [
            {"start": s.start_char, "end": s.end_char} for s in doc.sents
        ],
    })

entry = {
    "spacy_version": spacy.__version__,
    "pipeline": list(nlp2.pipe_names),
    "labels": list(pipe.labels),
    "cfg_overwrite": pipe.cfg["overwrite"] if isinstance(pipe.cfg, dict) and "overwrite" in pipe.cfg else None,
    "docs": docs_out,
}
with open(OUT / "senter_sv_expected.json", "w") as f:
    json.dump(entry, f, indent=1)
print("labels:", entry["labels"], "pipeline:", entry["pipeline"])
for d in docs_out[:3]:
    print("  ", json.dumps(d)[:160])
print("done")
