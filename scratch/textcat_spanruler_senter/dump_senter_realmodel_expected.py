"""Ground truth for the enabled-senter copy of sv_core_news_sm: doc.to_json
per probe text (sents + is_sent_start)."""
import json
import warnings
from pathlib import Path

import spacy
warnings.filterwarnings("ignore")
assert spacy.__version__ == "3.8.21"

PKG = Path(__file__).parent / "sv_core_news_sm_senter_enabled"
OUT = Path(__file__).parent / "senter_realmodel_expected.json"

TEXTS = [
    "Apple överväger att köpa en startup från Storbritannien för en miljard dollar.",
    "Dr. Smith mötte Anna i Stockholm. De talade om projektet. Det gick bra!",
    "Solen skiner. Vi går till stranden? Ja, låt oss göra det.",
    "Detta är en mycket lång mening som inte innehåller några skiljetecken alltså förväntas den inte delas upp i flera meningar av modellen",
    "",
    "Hej.",
]

nlp = spacy.load(str(PKG))
assert "senter" in nlp.pipe_names, nlp.pipe_names
assert "parser" in nlp.pipe_names
out = []
for text in TEXTS:
    doc = nlp(text)
    out.append({
        "text": text,
        "n_tokens": len(doc),
        "is_sent_start": [
            None if t.is_sent_start is None else bool(t.is_sent_start) for t in doc
        ],
        "sents": [{"start": s.start_char, "end": s.end_char} for s in doc.sents],
    })
OUT.write_text(json.dumps({"spacy_version": spacy.__version__, "docs": out}, indent=1))
print("wrote", OUT)
for d in out[:3]:
    print("  sents:", [x["start"] for x in d["sents"]], "tokens:", d["n_tokens"])
